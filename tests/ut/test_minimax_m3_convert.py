# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU tests for MiniMax-M3 / M3.1-Flash weight conversion (offline (de)quantization, stacking, DCP I/O)."""

import importlib
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoConfig, AutoModelForImageTextToText

from fsdp_training.checkpoint import offline_converter as cli
from fsdp_training.checkpoint.quant_utils import (
    dequant_mxfp8,
    dequant_nvfp4,
    is_quantized_tensor,
    nvfp4_global_scale,
)
from fsdp_training.models.minimax_m3_1_flash.convert import MiniMaxM3WeightTransformPipeline
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.register import ckpt_register, model_register

# The modeling bridge needs the FSDPTurbo model package; weight conversion does not.
TURBO_MODEL_PACKAGE = "fsdp_turbo.models.minimax.minimax_m3_1_flash"


def _turbo_model_installed() -> bool:
    try:
        return importlib.util.find_spec(TURBO_MODEL_PACKAGE) is not None
    except ImportError:
        # find_spec raises when a parent package is missing.
        return False


requires_turbo = pytest.mark.skipif(
    not _turbo_model_installed(),
    reason=f"{TURBO_MODEL_PACKAGE} is not installed",
)


FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
LAYER = "language_model.model.layers"
HIDDEN, EXPERT_DIM, NUM_EXPERTS = 32, 16, 2


def make_mxfp8(rows, cols, seed):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, cols, generator=generator).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 134, (rows, cols // 32), generator=generator, dtype=torch.uint8)
    expected = (
        weight.to(torch.float32).view(rows, -1, 32) * torch.pow(2.0, scale.to(torch.float32) - 127).unsqueeze(-1)
    ).view(rows, cols).to(torch.bfloat16)
    return weight, scale, expected


def make_nvfp4(rows, cols, seed):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (rows, cols), generator=generator, dtype=torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scale = (torch.rand(rows, cols // 16, generator=generator) + 0.5).to(torch.float8_e4m3fn)
    global_scale = torch.tensor(4.0)
    values = torch.tensor([FP4_VALUES[c] for c in codes.flatten().tolist()]).view(rows, cols)
    group_scale = scale.to(torch.float32) / global_scale
    expected = (values.view(rows, -1, 16) * group_scale.unsqueeze(-1)).view(rows, cols).to(torch.bfloat16)
    return packed, scale, global_scale, expected


def write_hf(directory, shards, config):
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for filename, weights in shards.items():
        save_file(weights, directory / filename)
        weight_map.update(dict.fromkeys(weights, filename))
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


def read_hf(directory):
    tensors = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        tensors.update(load_file(path))
    return tensors


def base_config(**extra):
    config = {"model_type": "minimax_m3_vl", "text_config": {"num_local_experts": NUM_EXPERTS}}
    config.update(extra)
    return config


def build_quantized_m31_hf(hf: Path, *, model_type: str = "minimax_m3_vl", include_auto_map: bool = False):
    """Write a two-shard quantized MiniMax-M3.1-Flash checkpoint and return (hf, source, expected_dcp, expected_hf)."""
    expected_dcp, expected_hf, shard0, shard1 = {}, {}, {}, {}

    # Dense layer 0: MXFP8 q_proj, BF16 norm and mlp.
    q_weight, q_scale, q_expected = make_mxfp8(8, HIDDEN, seed=1)
    shard0[f"{LAYER}.0.self_attn.q_proj.weight"] = q_weight
    shard0[f"{LAYER}.0.self_attn.q_proj.weight_scale_inv"] = q_scale
    expected_dcp["model.language_model.layers.0.self_attn.q_proj.weight"] = q_expected
    expected_hf[f"{LAYER}.0.self_attn.q_proj.weight"] = q_expected

    norm = torch.arange(HIDDEN, dtype=torch.float32).to(torch.bfloat16)
    shard0[f"{LAYER}.0.input_layernorm.weight"] = norm
    expected_dcp["model.language_model.layers.0.input_layernorm.weight"] = norm
    expected_hf[f"{LAYER}.0.input_layernorm.weight"] = norm

    gate, up = torch.randn(24, HIDDEN).bfloat16(), torch.randn(24, HIDDEN).bfloat16()
    shard0[f"{LAYER}.0.mlp.gate_proj.weight"], shard0[f"{LAYER}.0.mlp.up_proj.weight"] = gate, up
    expected_dcp["model.language_model.layers.0.mlp.gate_up_proj.weight"] = torch.cat([gate, up])
    expected_hf[f"{LAYER}.0.mlp.gate_proj.weight"] = gate
    expected_hf[f"{LAYER}.0.mlp.up_proj.weight"] = up

    embed = torch.randn(10, HIDDEN).bfloat16()
    shard0["language_model.model.embed_tokens.weight"] = embed
    expected_dcp["model.language_model.embed_tokens.weight"] = embed
    expected_hf["language_model.model.embed_tokens.weight"] = embed

    merge_bias = torch.ones(4).bfloat16()
    shard0["patch_merge_mlp.linear_1.bias"] = merge_bias
    expected_dcp["model.multi_modal_projector.merge_linear_1.bias"] = merge_bias
    expected_hf["patch_merge_mlp.linear_1.bias"] = merge_bias

    # Sparse layer 1: indexer, router, shared experts and NVFP4 routed experts.
    moe = f"{LAYER}.1.block_sparse_moe"
    idx_weight, idx_scale, idx_expected = make_mxfp8(8, HIDDEN, seed=2)
    shard1[f"{LAYER}.1.self_attn.index_q_proj.weight"] = idx_weight
    shard1[f"{LAYER}.1.self_attn.index_q_proj.weight_scale_inv"] = idx_scale
    expected_dcp["model.language_model.layers.1.self_attn.indexer.q_proj.weight"] = idx_expected
    expected_hf[f"{LAYER}.1.self_attn.index_q_proj.weight"] = idx_expected

    shard1[f"{LAYER}.1.self_attn.index_k_norm.weight"] = norm
    expected_dcp["model.language_model.layers.1.self_attn.indexer.k_norm.weight"] = norm
    expected_hf[f"{LAYER}.1.self_attn.index_k_norm.weight"] = norm

    gate_weight = torch.randn(NUM_EXPERTS, HIDDEN)
    shard1[f"{moe}.gate.weight"] = gate_weight
    expected_dcp["model.language_model.layers.1.mlp.gate.weight"] = gate_weight
    expected_hf[f"{moe}.gate.weight"] = gate_weight

    bias = torch.zeros(NUM_EXPERTS)
    shard1[f"{moe}.e_score_correction_bias"] = bias
    expected_dcp["model.language_model.layers.1.mlp.gate.e_score_correction_bias"] = bias
    expected_hf[f"{moe}.e_score_correction_bias"] = bias

    shared = {}
    for seed, name in enumerate(("gate_proj", "up_proj", "down_proj"), start=10):
        weight, scale, deq = make_mxfp8(HIDDEN, HIDDEN, seed)
        shard1[f"{moe}.shared_experts.{name}.weight"] = weight
        shard1[f"{moe}.shared_experts.{name}.weight_scale_inv"] = scale
        shared[name] = deq
        expected_hf[f"{moe}.shared_experts.{name}.weight"] = deq
    expected_dcp["model.language_model.layers.1.mlp.shared_experts.gate_up_proj.weight"] = torch.cat(
        [shared["gate_proj"], shared["up_proj"]]
    )
    expected_dcp["model.language_model.layers.1.mlp.shared_experts.down_proj.weight"] = shared["down_proj"]

    gate_up, down = [], []
    for expert in range(NUM_EXPERTS):
        parts = {}
        for offset, name in enumerate(("w1", "w2", "w3")):
            rows, cols = (HIDDEN, EXPERT_DIM) if name == "w2" else (EXPERT_DIM, HIDDEN)
            packed, scale, global_scale, deq = make_nvfp4(rows, cols, seed=100 + expert * 3 + offset)
            base = f"{moe}.experts.{expert}.{name}"
            shard1[f"{base}.weight_packed"] = packed
            shard1[f"{base}.weight_scale"] = scale
            shard1[f"{base}.weight_global_scale"] = global_scale
            shard1[f"{base}.input_global_scale"] = torch.tensor(1.0)
            parts[name] = deq
            expected_hf[f"{base}.weight"] = deq
        gate_up.append(torch.cat([parts["w1"], parts["w3"]]))
        down.append(parts["w2"])
    expected_dcp["model.language_model.layers.1.mlp.experts.gate_up_proj"] = torch.stack(gate_up)
    expected_dcp["model.language_model.layers.1.mlp.experts.down_proj"] = torch.stack(down)

    extra = {"quantization_config": {"quant_method": "mxfp8"}}
    if include_auto_map:
        extra["auto_map"] = {"AutoConfig": "x.Y"}
    config = {"model_type": model_type, "text_config": {"num_local_experts": NUM_EXPERTS}, **extra}
    write_hf(
        hf,
        {"model-00001-of-00002.safetensors": shard0, "model-00002-of-00002.safetensors": shard1},
        config,
    )
    (hf / "tokenizer.json").write_text("{}", encoding="utf-8")
    (hf / "dspark").mkdir()
    (hf / "dspark" / "draft.safetensors").write_bytes(b"draft")
    return hf, {**shard0, **shard1}, expected_dcp, expected_hf


@pytest.fixture
def m31_checkpoint(tmp_path):
    """Two HF shards: layer 0 (dense, MXFP8) and layer 1 (sparse, NVFP4 experts + MXFP8 linears)."""
    hf, source, expected_dcp, expected_hf = build_quantized_m31_hf(tmp_path / "hf", include_auto_map=True)
    return hf, source, expected_dcp, expected_hf


def test_registered_for_minimax_m3_1_flash():
    assert ckpt_register.get("minimax_m3_1_flash") is MiniMaxM3WeightTransformPipeline
    assert "minimax_m3_vl" not in ckpt_register
    cli.auto_loading_converter("minimax_m3_1_flash", cli.build_parser())


@requires_turbo
def test_model_registered_from_turbo_implementation():
    bridge = importlib.import_module("fsdp_training.models.minimax_m3_1_flash.adaptor")
    turbo = importlib.import_module(TURBO_MODEL_PACKAGE)
    registered = model_register.get("minimax_m3_1_flash")
    assert registered is bridge.MiniMaxM31FlashSparseForConditionalGeneration
    assert issubclass(registered, turbo.MiniMaxM31FlashSparseForConditionalGeneration)
    with pytest.raises(KeyError):
        model_register.get("minimax_m3_vl")


def test_dequant_mxfp8_known_values():
    weight = torch.full((1, 32), 1.5).to(torch.float8_e4m3fn)
    assert torch.equal(
        dequant_mxfp8(weight, torch.tensor([[128]], dtype=torch.uint8)),
        torch.full((1, 32), 3.0).bfloat16(),
    )
    assert torch.equal(
        dequant_mxfp8(weight, torch.tensor([[126]], dtype=torch.uint8)),
        torch.full((1, 32), 0.75).bfloat16(),
    )
    with pytest.raises(ValueError, match="MXFP8 scale shape"):
        dequant_mxfp8(weight, torch.zeros(1, 2, dtype=torch.uint8))


def test_dequant_nvfp4_known_values():
    codes = torch.arange(16, dtype=torch.uint8).view(1, 16)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    out = dequant_nvfp4(packed, torch.tensor([[2.0]]).to(torch.float8_e4m3fn), torch.tensor(4.0))
    assert out.tolist() == [[v * 0.5 for v in FP4_VALUES]]
    with pytest.raises(ValueError, match="NVFP4 scale shape"):
        dequant_nvfp4(packed, torch.zeros(1, 2).to(torch.float8_e4m3fn), torch.tensor(1.0))


@pytest.mark.parametrize("shuffle_seed", [None, 0, 1])
def test_dequantize_pairs_quantized_tensors_in_any_order(m31_checkpoint, shuffle_seed):
    hf, source, _, expected_hf = m31_checkpoint
    pipeline = MiniMaxM3WeightTransformPipeline(hf_dir=str(hf))
    items = list(source.items())
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(items)
    converted = {}
    for key, tensor in items:
        result = pipeline.dequantize(key, tensor)
        if result is not None:
            converted[result[0]] = result[1]
    assert converted.keys() == expected_hf.keys()
    for key, tensor in expected_hf.items():
        assert converted[key].dtype == tensor.dtype, key
        assert torch.equal(converted[key], tensor), key
    assert not any(getattr(pipeline, name) for name in vars(pipeline) if name.startswith("_buffered"))


def test_hf_to_dcp_stacks_bf16_weights(m31_checkpoint):
    hf, _, expected_dcp, expected_hf = m31_checkpoint
    pipeline = MiniMaxM3WeightTransformPipeline(hf_dir=str(hf))
    converted = {}
    for key, tensor in expected_hf.items():
        result = pipeline.hf_to_dcp(key, tensor)
        if result is not None:
            converted[result[0]] = result[1]
    assert converted.keys() == expected_dcp.keys()
    for key, tensor in expected_dcp.items():
        assert torch.equal(converted[key], tensor), key


def test_hf_to_dcp_rejects_quantized_tensors(m31_checkpoint):
    hf, source, _, _ = m31_checkpoint
    pipeline = MiniMaxM3WeightTransformPipeline(hf_dir=str(hf))
    key = f"{LAYER}.1.block_sparse_moe.experts.0.w1.weight_packed"
    with pytest.raises(ValueError, match="offline_converter dequantize"):
        pipeline.hf_to_dcp(key, source[key])


def test_incomplete_expert_group_stays_buffered(m31_checkpoint):
    hf, source, _, _ = m31_checkpoint
    pipeline = MiniMaxM3WeightTransformPipeline(hf_dir=str(hf))
    key = f"{LAYER}.1.block_sparse_moe.experts.0.w1.weight_packed"
    assert pipeline.dequantize(key, source[key]) is None
    assert pipeline._buffered_nvfp4


def test_offline_dequantize_writes_bf16_hf_and_assets(m31_checkpoint, tmp_path):
    hf, _, expected_dcp, expected_hf = m31_checkpoint
    bf16 = tmp_path / "bf16"
    cli.dequantize("minimax_m3_1_flash", str(hf), str(bf16))

    actual = read_hf(bf16)
    assert actual.keys() == expected_hf.keys()
    for key, tensor in expected_hf.items():
        assert torch.equal(actual[key], tensor), key
    index = json.loads((bf16 / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == expected_hf.keys()
    assert all((bf16 / name).is_file() for name in set(index["weight_map"].values()))

    config = json.loads((bf16 / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in config
    assert config["model_type"] == "minimax_m3_vl"
    assert (bf16 / "tokenizer.json").is_file()
    # Everything except the main weights is copied unchanged, including the DSpark draft head.
    assert (bf16 / "dspark" / "draft.safetensors").read_bytes() == b"draft"

    dcp = tmp_path / "dcp"
    cli.hf_to_dcp("minimax_m3_1_flash", str(bf16), str(dcp))
    metadata = FileSystemReader(str(dcp / "release")).read_metadata()
    shapes = {key: tuple(meta.size) for key, meta in metadata.state_dict_metadata.items() if key.startswith("model.")}
    assert shapes == {f"model.{key}": tuple(tensor.shape) for key, tensor in expected_dcp.items()}


def test_hf_to_dcp_on_quantized_checkpoint_fails_fast(m31_checkpoint, tmp_path):
    hf, _, _, _ = m31_checkpoint
    with pytest.raises(ValueError, match="offline_converter dequantize"):
        cli.hf_to_dcp("minimax_m3_1_flash", str(hf), str(tmp_path / "dcp"))


def test_bf16_round_trip(tmp_path):
    """A BF16 MiniMax-M3 checkpoint passes through unchanged and exports back to the identical HF layout."""
    shard0, shard1 = {}, {}
    moe = f"{LAYER}.1.block_sparse_moe"
    shard0[f"{LAYER}.0.mlp.gate_proj.weight"] = torch.randn(6, 4).bfloat16()
    shard0[f"{LAYER}.0.mlp.up_proj.weight"] = torch.randn(6, 4).bfloat16()
    shard0[f"{LAYER}.0.mlp.down_proj.weight"] = torch.randn(4, 6).bfloat16()
    shard0[f"{LAYER}.0.self_attn.index_q_proj.weight"] = torch.randn(4, 4).bfloat16()
    shard0[f"{LAYER}.0.self_attn.index_k_norm.weight"] = torch.randn(4).bfloat16()
    shard0["language_model.lm_head.weight"] = torch.randn(8, 4).bfloat16()
    shard0["vision_tower.vision_model.embeddings.patch_embedding.weight"] = torch.randn(4, 4).bfloat16()
    shard0["vision_tower.vision_model.encoder.layers.0.fc1.weight"] = torch.randn(4, 4).bfloat16()
    shard0["vision_tower.vision_model.post_layernorm.weight"] = torch.randn(4).bfloat16()
    shard0["multi_modal_projector.linear_1.weight"] = torch.randn(4, 4).bfloat16()
    shard0["patch_merge_mlp.linear_1.weight"] = torch.randn(4, 4).bfloat16()
    shard1[f"{moe}.gate.weight"] = torch.randn(NUM_EXPERTS, 4)
    shard1[f"{moe}.e_score_correction_bias"] = torch.randn(NUM_EXPERTS)
    for name in ("gate_proj", "up_proj", "down_proj"):
        shard1[f"{moe}.shared_experts.{name}.weight"] = torch.randn(4, 4).bfloat16()
    for expert in range(NUM_EXPERTS):
        shard1[f"{moe}.experts.{expert}.w1.weight"] = torch.randn(3, 4).bfloat16()
        shard1[f"{moe}.experts.{expert}.w2.weight"] = torch.randn(4, 3).bfloat16()
        shard1[f"{moe}.experts.{expert}.w3.weight"] = torch.randn(3, 4).bfloat16()
    origin = tmp_path / "origin"
    write_hf(
        origin,
        {"model-00001-of-00002.safetensors": shard0, "model-00002-of-00002.safetensors": shard1},
        base_config(),
    )

    dcp, export = tmp_path / "dcp", tmp_path / "export"
    cli.hf_to_dcp("minimax_m3_1_flash", str(origin), str(dcp))
    cli.dcp_to_hf("minimax_m3_1_flash", str(dcp), str(export), str(origin))

    actual = {}
    for path in export.glob("*.safetensors"):
        actual.update(load_file(path))
    expected = {**shard0, **shard1}
    assert actual.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(actual[key], tensor), key


def run_cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", "fsdp_training.checkpoint.offline_converter", *args],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "model_type",
    ["minimax_m3_vl", pytest.param("minimax_m3_1_flash", marks=requires_turbo)],
)
def test_quantized_round_trip_through_offline_cli(tmp_path, model_type):
    """Quantized HF -> dequantize -> DCP -> BF16 HF -> quantize restores the original quantized layout."""
    hf, source, _, expected_hf = build_quantized_m31_hf(
        tmp_path / "origin",
        model_type=model_type,
        include_auto_map=False,
    )
    bf16, dcp, export, requantized = (tmp_path / name for name in ("bf16", "dcp", "export", "requantized"))
    model_id = ("--model_id", "minimax_m3_1_flash")
    run_cli("dequantize", *model_id, "--hf_dir", str(hf), "--save_dir", str(bf16))
    run_cli("hf_to_dcp", *model_id, "--hf_dir", str(bf16), "--dcp_dir", str(dcp))
    run_cli("dcp_to_hf", *model_id, "--dcp_dir", str(dcp), "--hf_dir", str(export), "--origin_hf_dir", str(bf16))

    # The BF16 export matches the dequantized checkpoint exactly and carries no quantization_config.
    actual = read_hf(export)
    assert actual.keys() == expected_hf.keys()
    for key, tensor in expected_hf.items():
        assert actual[key].dtype == tensor.dtype, key
        assert torch.equal(actual[key], tensor), key
    exported_config = json.loads((export / "config.json").read_text(encoding="utf-8"))
    assert exported_config["model_type"] == model_type
    assert "quantization_config" not in exported_config

    run_cli("quantize", *model_id, "--hf_dir", str(export), "--save_dir", str(requantized), "--origin_hf_dir", str(hf))

    # The quantized export has the original keys, dtypes and shapes, plus the original assets.
    requantized_tensors = read_hf(requantized)
    assert requantized_tensors.keys() == source.keys()
    for key, tensor in source.items():
        assert requantized_tensors[key].dtype == tensor.dtype, key
        assert requantized_tensors[key].shape == tensor.shape, key
    for key in source:
        if key.endswith(("input_global_scale",)) or not is_quantized_tensor(key, source[key]):
            assert torch.equal(requantized_tensors[key], source[key]), key
    index = json.loads((requantized / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == set(source)
    config = json.loads((requantized / "config.json").read_text(encoding="utf-8"))
    assert config["quantization_config"] == {"quant_method": "mxfp8"}
    assert (requantized / "dspark" / "draft.safetensors").is_file()
    # w1 and w3 of each routed expert share one global scale.
    for expert in range(NUM_EXPERTS):
        base = f"{LAYER}.1.block_sparse_moe.experts.{expert}"
        assert torch.equal(
            requantized_tensors[f"{base}.w1.weight_global_scale"],
            requantized_tensors[f"{base}.w3.weight_global_scale"],
        )

    # Dequantizing the requantized checkpoint gives back the BF16 weights within quantization error.
    redone = tmp_path / "redone"
    cli.dequantize("minimax_m3_1_flash", str(requantized), str(redone))
    for key, tensor in read_hf(redone).items():
        expected = expected_hf[key].float()
        error = (tensor.float() - expected).norm() / expected.norm().clamp_min(1e-6)
        assert error < 0.1, key


def test_quantize_shares_global_scale_between_w1_and_w3(m31_checkpoint):
    hf, _, _, expected_hf = m31_checkpoint
    pipeline = MiniMaxM3WeightTransformPipeline(hf_dir=str(hf))
    base = f"{LAYER}.1.block_sparse_moe.experts.0"
    w1 = torch.randn(EXPERT_DIM, HIDDEN).bfloat16()
    w3 = (torch.randn(EXPERT_DIM, HIDDEN) * 4).bfloat16()

    # The first of the pair waits for its partner; the input order does not matter.
    assert pipeline.quantize(f"{base}.w3.weight", w3) == {}
    out = pipeline.quantize(f"{base}.w1.weight", w1)
    assert not pipeline._buffered_nvfp4_gate_up

    shared = nvfp4_global_scale(w1, w3)
    assert torch.equal(out[f"{base}.w1.weight_global_scale"], out[f"{base}.w3.weight_global_scale"])
    torch.testing.assert_close(out[f"{base}.w1.weight_global_scale"].float(), shared.float())
    for name, weight in (("w1", w1), ("w3", w3)):
        restored = dequant_nvfp4(
            out[f"{base}.{name}.weight_packed"],
            out[f"{base}.{name}.weight_scale"],
            out[f"{base}.{name}.weight_global_scale"],
        )
        error = (restored.float() - weight.float()).norm() / weight.float().norm()
        assert error < 0.15, name

    # w2 keeps its own global scale and is returned at once.
    w2 = expected_hf[f"{base}.w2.weight"]
    out = pipeline.quantize(f"{base}.w2.weight", w2)
    torch.testing.assert_close(out[f"{base}.w2.weight_global_scale"].float(), nvfp4_global_scale(w2).float())


def test_model_arguments_pass_msa_implementation_through():
    # MSA is selected by the model-specific msa_implementation field, not by attn_implementation.
    args = ModelArguments(attn_implementation="flash_attention_2", msa_implementation="ascendc")
    assert args.msa_implementation == "ascendc"
    with pytest.raises(ValidationError):
        ModelArguments(attn_implementation="minimax_m3_msa")


@requires_turbo
@pytest.mark.parametrize("model_type", ["minimax_m3_vl", "minimax_m3_1_flash"])
def test_autoconfig_loads_legacy_and_flash_model_types(tmp_path, model_type):
    # Importing the plugin bridge runs the FSDPTurbo registration for both model types.
    importlib.import_module("fsdp_training.models.minimax_m3_1_flash.adaptor")
    m3_cfg_mod = importlib.import_module(f"{TURBO_MODEL_PACKAGE}.configuration_minimax_m3_1_flash")

    cfg_dir = tmp_path / model_type
    cfg_dir.mkdir()
    config_payload = {
        "model_type": model_type,
        "text_config": {"model_type": f"{model_type}_text", "num_local_experts": NUM_EXPERTS},
        "vision_config": {"model_type": f"{model_type}_vision"},
    }
    if model_type == "minimax_m3_vl":
        # Match the released checkpoint's nested configuration.
        config_payload["text_config"].pop("model_type")
        config_payload["vision_config"]["model_type"] = "clip_vision_model"
    (cfg_dir / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")

    cfg = AutoConfig.from_pretrained(str(cfg_dir), trust_remote_code=False, _attn_implementation="eager")
    assert cfg.model_type == model_type
    assert isinstance(cfg.text_config, m3_cfg_mod.MiniMaxM31FlashTextConfig)
    assert isinstance(cfg.vision_config, m3_cfg_mod.MiniMaxM31FlashVisionConfig)
    assert cfg.text_config._attn_implementation == "eager"
    assert cfg.vision_config._attn_implementation == "eager"
    turbo = importlib.import_module(TURBO_MODEL_PACKAGE)
    assert issubclass(
        AutoModelForImageTextToText._model_mapping[type(cfg)],
        turbo.MiniMaxM31FlashSparseForConditionalGeneration,
    )


def test_dequantize_copies_image_processor_unchanged(tmp_path):
    hf, _, _, _ = build_quantized_m31_hf(tmp_path / "hf", include_auto_map=False)
    (hf / "image_processor.py").write_text("# original image processor", encoding="utf-8")

    bf16 = tmp_path / "bf16"
    cli.dequantize("minimax_m3_1_flash", str(hf), str(bf16))

    assert (bf16 / "image_processor.py").read_bytes() == (hf / "image_processor.py").read_bytes()
