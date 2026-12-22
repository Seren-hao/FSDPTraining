import sys

from fsdp_training.config.config_manager import ConfigManager


def test_nested_cli_override_is_validated_and_applied(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trainer",
            "examples/qwen3_5/qwen3_5_35B_config.yaml",
            "training.train_iters=1",
            "training.load=/tmp/model",
        ],
    )

    args = ConfigManager(allow_register_yaml_fields=False).load_and_parse()

    assert args.training.train_iters == 1
    assert args.training.load == "/tmp/model"
