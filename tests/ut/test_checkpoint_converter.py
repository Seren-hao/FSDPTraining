"""CPU regression tests using real safetensors, DCP I/O and Qwen3.5 transforms."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from fsdp_training.checkpoint import offline_converter as cli
from fsdp_training.checkpoint import offline_utils as utils
from fsdp_training.utils.constants import LATEST_TXT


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


def test_unknown_pipeline():
    with pytest.raises(ValueError, match="No weight transform pipeline registered"):
        cli._build_required_transform("unknown-model", "unused")
