"""CPU regression tests using real safetensors, DCP I/O and Qwen3.5 transforms."""

import json
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from fsdp_training.checkpoint import offline_converter as cli
from fsdp_training.checkpoint import offline_utils as utils
from fsdp_training.utils.constants import LATEST_TXT
from fsdp_training.utils.register import import_plugin


def write_index(directory, shards):
    weight_map = {}
    total_size = 0
    for filename, weights in shards.items():
        save_file(weights, directory / filename)
        weight_map.update(dict.fromkeys(weights, filename))
        total_size += sum(t.numel() * t.element_size() for t in weights.values())
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return weight_map


@pytest.fixture
def hf_checkpoint(tmp_path):
    # Python API callers explicitly register converters; only the CLI auto-loads.
    import_plugin(["fsdp_training.models.qwen3_5_moe.convert"], strict=True)
    directory = tmp_path / "origin"
    directory.mkdir()
    config = {
        "model_type": "qwen3_5_moe",
        "text_config": {"num_experts": 2, "mtp_num_hidden_layers": 1},
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shards = {
        "model-00001-of-00003.safetensors": {
            "model.language_model.embed_tokens.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.arange(48, dtype=torch.float32).reshape(
                2, 6, 4
            ),
            "model.counter": torch.tensor([7], dtype=torch.int64),
        },
        "model-00002-of-00003.safetensors": {},
        "model-00003-of-00003.safetensors": {},
    }
    # Companion tensors live in different shards to exercise shared buffering
    # and reverse routing of one merged DCP tensor to multiple HF shards.
    for expert in range(2):
        for projection, offset in (("gate_proj", 10), ("up_proj", 20), ("down_proj", 30)):
            shape = (4, 3) if projection == "down_proj" else (3, 4)
            tensor = torch.arange(12, dtype=torch.float32).reshape(shape) + offset + expert
            shard = list(shards)[1 if projection == "gate_proj" else 2]
            shards[shard][f"mtp.layers.0.mlp.experts.{expert}.{projection}.weight"] = tensor
    weight_map = write_index(directory, shards)
    weights = {key: tensor for shard in shards.values() for key, tensor in shard.items()}
    return directory, weights, weight_map


def assert_export(directory, expected, weight_map):
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["weight_map"] == {key: weight_map[key] for key in expected}
    assert {p.name for p in directory.glob("*.safetensors")} == set(index["weight_map"].values())
    actual = {}
    for filename in set(index["weight_map"].values()):
        shard = load_file(directory / filename)
        assert shard
        assert set(shard) == {key for key, name in index["weight_map"].items() if name == filename}
        actual.update(shard)
    assert actual.keys() == expected.keys()
    for key, tensor in expected.items():
        assert actual[key].dtype == tensor.dtype
        assert torch.equal(actual[key], tensor), key
    assert index["metadata"]["total_size"] == sum(t.numel() * t.element_size() for t in actual.values())
    assert (directory / "config.json").is_file()


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("concrete_directory", [False, True])
def test_sharded_round_trip(hf_checkpoint, tmp_path, num_workers, concrete_directory):
    origin, weights, weight_map = hf_checkpoint
    # An unindexed tensor must not leak into DCP or the regenerated HF index.
    save_file({"stray": torch.ones(2)}, origin / "stray.safetensors")
    dcp = tmp_path / "dcp"
    cli.hf_to_dcp("qwen3_5_moe", str(origin), str(dcp), num_workers=num_workers)
    assert (dcp / LATEST_TXT).read_text(encoding="utf-8") == "release"
    assert (dcp / "release" / ".metadata").is_file()
    assert list((dcp / "release").glob("*.distcp"))
    output = tmp_path / "export"
    cli.dcp_to_hf(
        "qwen3_5_moe",
        str(dcp / "release" if concrete_directory else dcp),
        str(output),
        str(origin),
        num_workers=num_workers,
    )
    assert_export(output, weights, weight_map)


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("restore_mtp", [False, True])
def test_missing_mtp_export(hf_checkpoint, tmp_path, caplog, num_workers, restore_mtp):
    origin, weights, weight_map = hf_checkpoint
    regular = {key: tensor for key, tensor in weights.items() if not key.startswith("mtp.")}
    source = tmp_path / "without-mtp"
    source.mkdir()
    save_file(regular, source / "model.safetensors")
    dcp = tmp_path / "dcp"
    utils.hf_to_dcp_sharded(str(source), str(dcp), cli._build_required_transform("qwen3_5_moe", str(origin)))
    output = tmp_path / "export"
    cli.dcp_to_hf(
        "qwen3_5_moe",
        str(dcp),
        str(output),
        str(origin),
        to_bf16=True,
        num_workers=num_workers,
        keep_origin_mtp_weights=restore_mtp,
    )
    selected = weights if restore_mtp else regular
    expected = {key: tensor.bfloat16() if tensor.is_floating_point() else tensor for key, tensor in selected.items()}
    assert_export(output, expected, weight_map)
    if not restore_mtp:
        assert "MTP weights are absent" in caplog.text


@pytest.mark.parametrize("num_workers", [0, 2])
def test_existing_mtp_takes_precedence_over_origin(hf_checkpoint, tmp_path, num_workers):
    origin, weights, weight_map = hf_checkpoint
    dcp = tmp_path / "dcp"
    cli.hf_to_dcp("qwen3_5_moe", str(origin), str(dcp), num_workers=num_workers)
    # Change the fallback source after saving DCP. Export must retain DCP values.
    for shard in origin.glob("*.safetensors"):
        state = load_file(shard)
        save_file({key: tensor + 100 if key.startswith("mtp.") else tensor for key, tensor in state.items()}, shard)
    output = tmp_path / "export"
    cli.dcp_to_hf(
        "qwen3_5_moe",
        str(dcp),
        str(output),
        str(origin),
        to_bf16=True,
        num_workers=num_workers,
        keep_origin_mtp_weights=True,
    )
    expected = {key: tensor.bfloat16() if tensor.is_floating_point() else tensor for key, tensor in weights.items()}
    assert_export(output, expected, weight_map)


def test_unindexed_single_file_round_trip(hf_checkpoint, tmp_path):
    origin, weights, _ = hf_checkpoint
    source = tmp_path / "single"
    source.mkdir()
    (source / "config.json").write_bytes((origin / "config.json").read_bytes())
    save_file(weights, source / "weights.safetensors")
    dcp = tmp_path / "dcp"
    cli.hf_to_dcp("qwen3_5_moe", str(source), str(dcp))
    output = tmp_path / "export"
    cli.dcp_to_hf("qwen3_5_moe", str(dcp), str(output), str(source))
    assert not (output / "model.safetensors.index.json").exists()
    assert [path.name for path in output.glob("*.safetensors")] == ["weights.safetensors"]
    actual = load_file(output / "weights.safetensors")
    assert actual.keys() == weights.keys()
    for key, tensor in weights.items():
        assert actual[key].dtype == tensor.dtype
        assert torch.equal(actual[key], tensor), key


def test_missing_input_shard_fails_before_writing(hf_checkpoint, tmp_path):
    origin, _, _ = hf_checkpoint
    (origin / "model-00002-of-00003.safetensors").unlink()
    output = tmp_path / "dcp"
    with pytest.raises(FileNotFoundError, match="shards referenced by the index are missing"):
        cli.hf_to_dcp("qwen3_5_moe", str(origin), str(output))
    assert not output.exists()


def test_missing_regular_weight_fails_before_export(hf_checkpoint, tmp_path):
    origin, _, _ = hf_checkpoint
    dcp = tmp_path / "dcp"
    cli.hf_to_dcp("qwen3_5_moe", str(origin), str(dcp))
    index_file = origin / "model.safetensors.index.json"
    index = json.loads(index_file.read_text(encoding="utf-8"))
    index["weight_map"]["missing.weight"] = "missing.safetensors"
    index_file.write_text(json.dumps(index), encoding="utf-8")
    output = tmp_path / "export"
    with pytest.raises(RuntimeError, match="cannot be produced"):
        cli.dcp_to_hf("qwen3_5_moe", str(dcp), str(output), str(origin))
    assert not list(output.iterdir())


def test_missing_mtp_source_fails_before_export(hf_checkpoint, tmp_path):
    origin, weights, _ = hf_checkpoint
    source = tmp_path / "regular"
    source.mkdir()
    save_file({key: t for key, t in weights.items() if not key.startswith("mtp.")}, source / "model.safetensors")
    dcp = tmp_path / "dcp"
    utils.hf_to_dcp_sharded(str(source), str(dcp), cli._build_required_transform("qwen3_5_moe", str(origin)))
    (origin / "model-00002-of-00003.safetensors").unlink()
    output = tmp_path / "export"
    with pytest.raises(FileNotFoundError, match="shards referenced by the index are missing"):
        cli.dcp_to_hf("qwen3_5_moe", str(dcp), str(output), str(origin), keep_origin_mtp_weights=True)
    assert not list(output.iterdir())


@pytest.mark.parametrize("direction", ["hf_to_dcp", "dcp_to_hf"])
def test_nonempty_output_is_preserved(hf_checkpoint, tmp_path, direction):
    origin, _, _ = hf_checkpoint
    dcp = tmp_path / "dcp"
    cli.hf_to_dcp("qwen3_5_moe", str(origin), str(dcp))
    output = tmp_path / "occupied"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        if direction == "hf_to_dcp":
            cli.hf_to_dcp("qwen3_5_moe", str(origin), str(output))
        else:
            cli.dcp_to_hf("qwen3_5_moe", str(dcp), str(output), str(origin))
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert list(output.iterdir()) == [sentinel]


def test_incomplete_expert_group_does_not_publish_tracker(hf_checkpoint, tmp_path):
    origin, _, _ = hf_checkpoint
    shard = origin / "model-00003-of-00003.safetensors"
    weights = load_file(shard)
    del weights["mtp.layers.0.mlp.experts.1.up_proj.weight"]
    save_file(weights, shard)
    output = tmp_path / "dcp"
    with pytest.raises(RuntimeError, match="incomplete buffered tensor groups"):
        cli.hf_to_dcp("qwen3_5_moe", str(origin), str(output), num_workers=2)
    assert not (output / LATEST_TXT).exists()
    assert not (output / "release" / ".metadata").exists()


@pytest.mark.parametrize("tracker", ["release", "12", None])
def test_locate_checkpoint(tmp_path, tracker):
    name = "iter_0000012" if tracker == "12" else "release"
    checkpoint = tmp_path / name
    checkpoint.mkdir()
    (checkpoint / ".metadata").touch()
    if tracker:
        (tmp_path / LATEST_TXT).write_text(tracker, encoding="utf-8")
    assert utils.locate_dcp_storage_dir(tmp_path) == checkpoint
    assert utils.locate_dcp_storage_dir(checkpoint) == checkpoint


def test_ambiguous_checkpoint_requires_tracker(tmp_path):
    for name in ("release", "iter_0000012"):
        checkpoint = tmp_path / name
        checkpoint.mkdir()
        (checkpoint / ".metadata").touch()
    with pytest.raises(ValueError, match="Multiple DCP checkpoints"):
        utils.locate_dcp_storage_dir(tmp_path)
    (tmp_path / LATEST_TXT).write_text("12", encoding="utf-8")
    assert utils.locate_dcp_storage_dir(tmp_path) == tmp_path / "iter_0000012"


def test_stale_tracker_does_not_select_another_checkpoint(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    (release / ".metadata").touch()
    (tmp_path / LATEST_TXT).write_text("12", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="tracker points to a checkpoint without .metadata"):
        utils.locate_dcp_storage_dir(tmp_path)


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--num_workers", "-1"], "--num_workers must be"),
        ([], "--origin_hf_dir is required"),
    ],
)
def test_invalid_cli_arguments(extra, message, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["dcp_to_hf", "--model_id", "qwen3_5_moe", "--hf_dir", "out", "--dcp_dir", "in", *extra])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("model_id", ["unknown-model", "unknown_model"])
def test_unknown_pipeline(model_id):
    with pytest.raises(ValueError, match="No weight transform pipeline registered"):
        cli._build_required_transform(model_id, "unused")


def test_cli_lazily_loads_only_selected_converter(hf_checkpoint, tmp_path):
    origin, weights, weight_map = hf_checkpoint
    dcp = tmp_path / "lazy-dcp"
    output = tmp_path / "lazy-export"
    script = """
import sys
from fsdp_training.checkpoint import offline_converter as cli
from fsdp_training.utils.register import ckpt_register

assert not list(ckpt_register)
origin, dcp, output = sys.argv[1:]
try:
    cli._build_required_transform("qwen3_5_moe", origin)
except ValueError:
    pass
else:
    raise AssertionError("Python API should require explicit converter registration")
assert not list(ckpt_register)
cli.main(["hf_to_dcp", "--model_id", "qwen3_5_moe", "--hf_dir", origin, "--dcp_dir", dcp])
cli.main(["dcp_to_hf", "--model_id", "qwen3_5_moe", "--hf_dir", output,
          "--dcp_dir", dcp, "--origin_hf_dir", origin])
assert list(ckpt_register) == ["qwen3_5_moe"]
assert "fsdp_training.models.qwen3_5_moe.modeling_qwen3_5_moe" not in sys.modules
assert not any(name.startswith("fsdp_training.models.toy_model") for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(origin), str(dcp), str(output)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert_export(output, weights, weight_map)


def test_converter_dependency_error_is_preserved(monkeypatch):
    from fsdp_training.utils import register

    error = ModuleNotFoundError(
        "No module named 'missing_converter_dependency'",
        name="missing_converter_dependency",
    )

    def import_broken_converter(module_name):
        raise error

    monkeypatch.setattr(register.importlib, "import_module", import_broken_converter)
    with pytest.raises(ModuleNotFoundError) as caught:
        cli.main(["hf_to_dcp", "--model_id", "broken_converter", "--hf_dir", "in", "--dcp_dir", "out"])
    assert caught.value is error


def test_converter_module_must_register_requested_id(monkeypatch, capsys):
    monkeypatch.setattr(cli, "import_plugin", lambda plugin_list, **kwargs: None)
    with pytest.raises(SystemExit) as error:
        cli.main(["hf_to_dcp", "--model_id", "unregistered_converter", "--hf_dir", "in", "--dcp_dir", "out"])
    assert error.value.code == 2
    assert "did not register" in capsys.readouterr().err


@pytest.mark.parametrize("model_id", ["unknown-model", "unknown_model"])
def test_unknown_cli_converter(model_id, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["hf_to_dcp", "--model_id", model_id, "--hf_dir", "in", "--dcp_dir", "out"])
    assert error.value.code == 2
    assert "--plugin" in capsys.readouterr().err


def test_explicit_plugin_does_not_trigger_builtin_import(monkeypatch):
    from fsdp_training.utils.register import Register

    registry = Register()
    imports = []
    conversions = []

    def import_external_plugin(plugin_list, **kwargs):
        imports.append(plugin_list)
        assert plugin_list == ["external_converter"]
        registry.register("external-plugin")(object())

    monkeypatch.setattr(cli, "ckpt_register", registry)
    monkeypatch.setattr(cli, "import_plugin", import_external_plugin)
    monkeypatch.setattr(cli, "hf_to_dcp", lambda **kwargs: conversions.append(kwargs))
    cli.main(["hf_to_dcp", "--model_id", "external-plugin", "--hf_dir", "in",
              "--dcp_dir", "out", "--plugin", "external_converter"])
    assert imports == [["external_converter"]]
    assert conversions[0]["model_id"] == "external-plugin"


def test_plugin_default_mode_still_tolerates_missing_module(capsys):
    import_plugin(["missing_test_converter_plugin"])
    assert "Import failed: missing_test_converter_plugin" in capsys.readouterr().out


def test_lora_merge_export(tmp_path):
    """dcp_to_hf merges LoRA adapters in FP32 into base dtype (sharded & single-file),
    and exports the frozen base unchanged when alpha/rank are omitted."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemWriter

    import_plugin(["fsdp_training.models.qwen3_5_moe.convert"], strict=True)
    cfg = json.dumps({"model_type": "qwen3_5_moe", "text_config": {"num_experts": 2, "mtp_num_hidden_layers": 1}})
    embed_key = "model.language_model.embed_tokens.weight"
    proj_prefix = "model.language_model.layers.0.self_attn.q_proj"
    proj_key = f"{proj_prefix}.weight"

    embed = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    base = torch.ones(4, 4, dtype=torch.bfloat16)
    lora_a = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10
    lora_b = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10 - 0.5
    merged = (base.float() + (12.5 / 8) * (lora_b @ lora_a)).to(base.dtype)

    dcp_release = tmp_path / "dcp" / "release"
    dcp.save(
        {
            "model": {
                embed_key: embed,
                proj_key: base,
                f"{proj_prefix}.lora_A.default.weight": lora_a,
                f"{proj_prefix}.lora_B.default.weight": lora_b,
            }
        },
        storage_writer=FileSystemWriter(str(dcp_release)),
    )

    # Sharded origin: merged export + backwards-compatible plain export.
    sharded_origin = tmp_path / "origin_sharded"
    sharded_origin.mkdir()
    (sharded_origin / "config.json").write_text(cfg, encoding="utf-8")
    weight_map = write_index(
        sharded_origin,
        {
            "model-00001-of-00002.safetensors": {embed_key: embed},
            "model-00002-of-00002.safetensors": {proj_key: merged},
        },
    )
    cli.dcp_to_hf(
        "qwen3_5_moe", str(dcp_release), str(tmp_path / "out_merged"), str(sharded_origin), lora_alpha=12.5, lora_rank=8
    )
    assert_export(tmp_path / "out_merged", {embed_key: embed, proj_key: merged}, weight_map)

    cli.dcp_to_hf("qwen3_5_moe", str(dcp_release), str(tmp_path / "out_plain"), str(sharded_origin))
    assert_export(tmp_path / "out_plain", {embed_key: embed, proj_key: base}, weight_map)

    # Single-file origin: merged value overrides frozen base and drops raw adapters.
    single_origin = tmp_path / "origin_single"
    single_origin.mkdir()
    (single_origin / "config.json").write_text(cfg, encoding="utf-8")
    save_file({embed_key: embed, proj_key: merged}, single_origin / "model.safetensors")
    cli.dcp_to_hf(
        "qwen3_5_moe", str(dcp_release), str(tmp_path / "out_single"), str(single_origin), lora_alpha=12.5, lora_rank=8
    )
    single_out = load_file(tmp_path / "out_single" / "model.safetensors")
    assert set(single_out) == {embed_key, proj_key}
    assert torch.equal(single_out[embed_key], embed) and torch.equal(single_out[proj_key], merged)

    cli.dcp_to_hf("qwen3_5_moe", str(dcp_release), str(tmp_path / "out_single_plain"), str(single_origin))
    single_plain = load_file(tmp_path / "out_single_plain" / "model.safetensors")
    assert set(single_plain) == {embed_key, proj_key}
    assert torch.equal(single_plain[embed_key], embed) and torch.equal(single_plain[proj_key], base)


@pytest.mark.parametrize(
    ("lora_alpha", "lora_rank", "pattern"),
    [
        (16, None, "must be provided together"),
        (None, 8, "must be provided together"),
        (16, 0, "lora_rank must be positive"),
        (16, -8, "lora_rank must be positive"),
        (0, 8, "lora_alpha must be a finite positive number"),
        (-16.5, 8, "lora_alpha must be a finite positive number"),
        (float("nan"), 8, "lora_alpha must be a finite positive number"),
    ],
)
def test_lora_args_validation(lora_alpha, lora_rank, pattern):
    """Both CLI and Python dcp_to_hf reject unpaired or non-positive LoRA args."""
    with pytest.raises(ValueError, match=pattern):
        cli.dcp_to_hf("qwen3_5_moe", "dcp", "out", "origin", lora_alpha=lora_alpha, lora_rank=lora_rank)
    argv = [
        "dcp_to_hf", "--model_id", "qwen3_5_moe", "--dcp_dir", "dcp", "--hf_dir", "out", "--origin_hf_dir", "origin"
    ]
    if lora_alpha is not None:
        argv += ["--lora_alpha", str(lora_alpha)]
    if lora_rank is not None:
        argv += ["--lora_rank", str(lora_rank)]
    with pytest.raises(SystemExit):
        cli.main(argv)
