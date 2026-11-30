# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""CPU tests for the shared quantization helpers and the quantize/dequantize interface."""

import json

import pytest
import torch
from safetensors.torch import save_file

from fsdp_training.checkpoint.convert import WeightTransformPipeline
from fsdp_training.checkpoint.quant_utils import (
    MXFP8,
    NVFP4,
    QuantizedCheckpointLayout,
    copy_hf_assets,
    dequant_mxfp8,
    dequant_nvfp4,
    is_quantized_tensor,
    nvfp4_global_scale,
    parse_nvfp4_key,
    quant_mxfp8,
    quant_nvfp4,
    strip_quantization_config,
)

FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


class IdentityPipeline(WeightTransformPipeline):
    """A pipeline that only implements the training conversion."""

    def hf_to_dcp(self, key, tensor, **kwargs):
        return key, tensor

    def dcp_to_hf(self, key, tensor, **kwargs):
        return {key: tensor}


def test_quantization_interface_is_optional():
    pipeline = IdentityPipeline()
    tensor = torch.ones(2, 2)
    with pytest.raises(NotImplementedError, match="dequantization"):
        pipeline.dequantize("a.weight", tensor)
    with pytest.raises(NotImplementedError, match="quantization"):
        pipeline.quantize("a.weight", tensor)


def test_mxfp8_quantize_round_trip():
    weight = torch.randn(4, 64, generator=torch.Generator().manual_seed(0)).bfloat16()
    quantized, scale = quant_mxfp8(weight)
    assert quantized.dtype == torch.float8_e4m3fn and quantized.shape == weight.shape
    assert scale.dtype == torch.uint8 and scale.shape == (4, 2)
    restored = dequant_mxfp8(quantized, scale)
    torch.testing.assert_close(restored.float(), weight.float(), rtol=0.07, atol=1e-2)

    # FP8 values times a power-of-two scale survive a second round trip unchanged.
    again = dequant_mxfp8(*quant_mxfp8(restored))
    assert torch.equal(again, restored)


def test_mxfp8_quantize_zero_block_and_shape_errors():
    weight = torch.zeros(1, 32)
    quantized, scale = quant_mxfp8(weight)
    assert torch.equal(dequant_mxfp8(quantized, scale), weight.bfloat16())
    with pytest.raises(ValueError, match="multiple of the block size"):
        quant_mxfp8(torch.zeros(1, 30))
    with pytest.raises(ValueError, match="2-D"):
        quant_mxfp8(torch.zeros(32))


def test_nvfp4_quantize_known_values():
    values = torch.tensor([FP4_VALUES], dtype=torch.float32)
    packed, scale, global_scale = quant_nvfp4(values, global_scale=torch.tensor(448.0))
    # The group maximum (6) maps onto FP4 max with group scale 448 / 448 = 1.
    assert scale.to(torch.float32).item() == 448.0
    out = dequant_nvfp4(packed, scale, global_scale)
    assert out.float().tolist() == [[abs(v) if v == 0 else v for v in FP4_VALUES]]


def test_nvfp4_global_scale_uses_joint_maximum():
    small, large = torch.full((2, 16), 0.5), torch.full((2, 16), -3.0)
    assert nvfp4_global_scale(small).item() == pytest.approx(448 * 6 / 0.5)
    assert nvfp4_global_scale(small, large).item() == pytest.approx(448 * 6 / 3.0)
    assert nvfp4_global_scale(torch.zeros(2, 16)).item() == 1.0


def test_nvfp4_quantize_round_trip_keeps_codes():
    weight = torch.randn(4, 64, generator=torch.Generator().manual_seed(1)).bfloat16()
    packed, scale, global_scale = quant_nvfp4(weight)
    assert packed.dtype == torch.uint8 and packed.shape == (4, 32)
    assert scale.dtype == torch.float8_e4m3fn and scale.shape == (4, 4)
    assert global_scale.dtype == torch.float32 and global_scale.dim() == 0
    restored = dequant_nvfp4(packed, scale, global_scale)
    relative = (restored.float() - weight.float()).norm() / weight.float().norm()
    assert relative < 0.15

    # Requantizing dequantized values keeps every FP4 code.
    packed_again, _, _ = quant_nvfp4(restored)
    assert torch.equal(packed_again, packed)


def test_parse_and_detect_quantized_keys():
    assert parse_nvfp4_key("a.b.weight_packed") == ("a.b", "weight_packed")
    assert parse_nvfp4_key("a.b.input_global_scale") == ("a.b", "input_global_scale")
    assert parse_nvfp4_key("a.b.weight") is None
    assert parse_nvfp4_key("weight_packed") is None, "a bare key has no base path"
    bf16 = torch.ones(1, dtype=torch.bfloat16)
    assert is_quantized_tensor("a.weight_scale_inv", torch.ones(1, dtype=torch.uint8))
    assert is_quantized_tensor("a.weight", torch.ones(1).to(torch.float8_e4m3fn))
    assert is_quantized_tensor("a.weight_packed", bf16)
    assert not is_quantized_tensor("a.weight", bf16)


@pytest.mark.parametrize("with_index", [True, False])
def test_quantized_checkpoint_layout(tmp_path, with_index):
    tensors = {
        "fp4.weight_packed": torch.zeros(2, 8, dtype=torch.uint8),
        "fp4.weight_scale": torch.ones(2, 1).to(torch.float8_e4m3fn),
        "fp4.weight_global_scale": torch.tensor(2.0),
        "fp4.input_global_scale": torch.tensor(3.0),
        "fp8.weight": torch.zeros(2, 32).to(torch.float8_e4m3fn),
        "fp8.weight_scale_inv": torch.zeros(2, 1, dtype=torch.uint8),
        "norm.weight": torch.ones(2, dtype=torch.bfloat16),
    }
    save_file(tensors, tmp_path / "model-00001-of-00001.safetensors")
    if with_index:
        weight_map = dict.fromkeys(tensors, "model-00001-of-00001.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    layout = QuantizedCheckpointLayout(tmp_path)
    assert layout.is_quantized
    assert layout.format_of("fp4.weight") == NVFP4
    assert layout.format_of("fp8.weight") == MXFP8
    assert layout.format_of("norm.weight") is None
    assert "fp4.input_global_scale" in layout and "missing" not in layout
    assert layout.load("fp4.input_global_scale").item() == 3.0


def test_strip_quantization_config(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"model_type": "demo", "quantization_config": {"format": "nvfp4-pack-quantized"}}),
        encoding="utf-8",
    )
    strip_quantization_config(config_path)
    assert json.loads(config_path.read_text(encoding="utf-8")) == {"model_type": "demo"}

    # A config without the key is left untouched, and a missing file is not an error.
    strip_quantization_config(config_path)
    strip_quantization_config(tmp_path / "missing.json")
    assert json.loads(config_path.read_text(encoding="utf-8")) == {"model_type": "demo"}


def test_copy_hf_assets_skips_only_top_level_weights_and_index(tmp_path):
    src, dst = tmp_path / "hf", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (src / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (src / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (src / ".gitattributes").write_text("*", encoding="utf-8")
    (src / "draft_head").mkdir()
    (src / "draft_head" / "config.json").write_text("{}", encoding="utf-8")

    (src / "draft_head" / "draft.safetensors").write_bytes(b"draft")

    copy_hf_assets(src, dst)
    assert sorted(path.name for path in dst.iterdir()) == [
        "chat_template.jinja", "config.json", "draft_head", "tokenizer.json"
    ]
    # Subdirectories are copied as they are, including their weight files.
    assert (dst / "draft_head" / "config.json").is_file()
    assert (dst / "draft_head" / "draft.safetensors").read_bytes() == b"draft"
