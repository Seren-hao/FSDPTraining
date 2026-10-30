import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from fsdp_training.tasks.lora.merge import merge_lora_checkpoint


def _read_tensor(path, key):
    with safe_open(path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def _fixture(tmp_path, adapter_prefix="model.proj"):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    save_file(
        {"model.proj.weight": torch.arange(6, dtype=torch.float32).reshape(3, 2)},
        base_dir / "model.safetensors",
        metadata={"format": "pt"},
    )
    (base_dir / "config.json").write_text('{"model_type":"tiny"}', encoding="utf-8")
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    adapter_path = adapter_dir / "adapter.safetensors"
    save_file(
        {
            f"{adapter_prefix}.lora_A.default.weight": torch.tensor([[1.0, 2.0]]),
            f"{adapter_prefix}.lora_B.default.weight": torch.tensor([[1.0], [2.0], [3.0]]),
        },
        adapter_path,
    )
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"lora_alpha": 2, "r": 1}), encoding="utf-8"
    )
    return base_dir, adapter_path


def test_merge_lora_checkpoint_reads_adapter_config_and_preserves_assets(tmp_path):
    base_dir, adapter_path = _fixture(tmp_path, "model.proj.base_layer")
    output_dir = tmp_path / "merged"

    count = merge_lora_checkpoint(str(base_dir), str(adapter_path), str(output_dir))

    expected = torch.arange(6, dtype=torch.float32).reshape(3, 2) + 2 * torch.tensor(
        [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]
    )
    assert count == 1
    assert torch.equal(_read_tensor(output_dir / "model.safetensors", "model.proj.weight"), expected)
    assert (output_dir / "config.json").is_file()


def test_merge_rejects_adapter_target_missing_from_base(tmp_path):
    base_dir, adapter_path = _fixture(tmp_path, "model.missing")

    with pytest.raises(KeyError, match="absent from the base checkpoint"):
        merge_lora_checkpoint(str(base_dir), str(adapter_path), str(tmp_path / "merged"))


def test_merge_refuses_nonempty_output(tmp_path):
    base_dir, adapter_path = _fixture(tmp_path)
    output_dir = tmp_path / "merged"
    output_dir.mkdir()
    (output_dir / "keep.txt").write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError, match="must be empty"):
        merge_lora_checkpoint(str(base_dir), str(adapter_path), str(output_dir))
