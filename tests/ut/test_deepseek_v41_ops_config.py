from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from fsdp_turbo.models.deepseek.deepseek_v41 import adapter as turbo_adapter
from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import HostOffloadEngram
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs

from fsdp_training.config.config_manager import ConfigManager
from fsdp_training.config.exception import ConfigValidationError
from fsdp_training.models.deepseek_v41 import modeling_deepseekv41 as training_model
from fsdp_training.models.modelhub import ModelHub
from fsdp_training.params.argument import Arguments
from fsdp_training.params.inference_args import InferenceArguments
from fsdp_training.params.model_args import ModelArguments

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = [
    ("tests/st/run_configs/finetune_deepseek_v41/deepseek_v41_config.yaml", 8, "eager"),
    ("tests/poc/deepseek_v41/config_4k_16p_A5_fp8.yaml", 16, "ascendc"),
]
OP_NAMES = (
    "sparse_flash_mla", "compressor", "hf32_linear", "einsum", "vision_flash_attention",
    "rope", "inplace_rope", "partial_rope", "mhc_pre_sinkhorn_premix", "mhc_post",
)


@pytest.fixture(autouse=True)
def isolated_model_fields(monkeypatch):
    # YAML registration must not leak backend defaults between test cases.
    monkeypatch.setattr(ModelArguments, "_dynamic_fields_info", ModelArguments._dynamic_fields_info.copy())


@pytest.fixture
def model_builder(monkeypatch):
    # Exercise Turbo's real public signature and validation without allocating a model.
    def build_backbone(model_args, **kwargs):
        backbone = torch.nn.Module()
        backbone.embed = HostOffloadEngram(2048, 128, layer_id=0)
        model = turbo_adapter.DeepseekV41ForCausalLMAdapter(backbone, model_args)
        model.set_context_parallel_group = Mock()
        return model

    monkeypatch.setattr(turbo_adapter, "_build_deepseek_v41_model", build_backbone)
    monkeypatch.setattr(
        training_model, "build_deepseek_v41_model_args", lambda **kwargs: ModelArgs(n_mtp_layers=0)
    )
    monkeypatch.setattr(
        training_model.PreTrainedTokenizerFast, "from_pretrained", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(training_model, "prepare_deepseek_v41_tokenizer", lambda *args: False)
    monkeypatch.setattr(training_model, "is_parallel_state_initialized", lambda: False)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        training_model, "prepare_deepseek_v41_model_for_fsdp", lambda model, **kwargs: model
    )
    monkeypatch.setattr(training_model, "initialize_deepseek_v41_model", lambda *args, **kwargs: None)
    builder = Mock(wraps=turbo_adapter.build_deepseek_v41_model)
    monkeypatch.setattr(training_model, "build_deepseek_v41_model", builder)
    return builder


@pytest.mark.parametrize("config_path,world_size,backend", CONFIGS)
@pytest.mark.parametrize("override", [None, "eager"])
def test_yaml_model_backends_reach_turbo_builder(monkeypatch, model_builder, config_path, world_size, backend, override):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    cli = ["trainer", str(ROOT / config_path)]
    if override is not None:
        cli.append(f"model.ops_sparse_flash_mla={override}")
    monkeypatch.setattr("sys.argv", cli)
    manager = ConfigManager()
    args = manager.load_and_parse()
    expected = {
        "sparse_flash_mla": override or backend,
        "compressor": backend,
        "hf32_linear": "ascendc",
        "einsum": "deepgemm" if world_size == 16 else "eager",
        "vision_flash_attention": backend,
        "rope": "ascendc",
        "inplace_rope": "triton" if backend == "ascendc" else "eager",
        "partial_rope": backend,
        "mhc_pre_sinkhorn_premix": backend,
        "mhc_post": backend,
    }
    assert not hasattr(args, "ops")
    assert not hasattr(args.model, "ops")
    assert not any("." in name for name in args.model.to_dict())
    for name, selection in expected.items():
        assert getattr(args.model, f"ops_{name}") == selection
    original_model_config = args.model.to_dict()
    monkeypatch.setattr(
        "fsdp_training.models.modelhub.AutoConfig.from_pretrained", Mock(side_effect=OSError("local model"))
    )

    model = ModelHub.build(args.model, args.features, args.training)

    assert model.model_args.ops == expected
    assert model_builder.call_count == 1
    assert args.model.to_dict() == original_model_config
    assert model._gradient_offload_tables == (model.model.embed,)


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("backend", ["eager", "ascendc", None])
def test_model_backends_forwarded_without_mutating_input(model_builder, materialize, backend):
    selections = {f"ops_{name}": backend for name in OP_NAMES}
    config = ModelArguments(model_name_or_path="local-model", **selections)
    original_config = config.to_dict()
    model = training_model.deepseek_v41ForConditionalGeneration._build(config, materialize=materialize)

    expected = dict.fromkeys(OP_NAMES, backend)
    expected["partial_rope"] = backend or "eager"
    assert model.model_args.ops == expected
    assert model_builder.call_args.kwargs["ops"] == dict.fromkeys(OP_NAMES, backend)
    assert config.to_dict() == original_config


def test_omitted_model_backends_preserve_turbo_defaults(model_builder):
    config = ModelArguments(model_name_or_path="local-model")
    model = training_model.deepseek_v41ForConditionalGeneration._build(config, materialize=False)

    assert model_builder.call_args.kwargs["ops"] == {}
    assert model.model_args.ops == {"partial_rope": "eager"}


def test_additional_registered_operator_reaches_turbo(model_builder):
    config = ModelArguments(
        model_name_or_path="local-model",
        ops_rotary_mul="eager",
        other_ops_compressor="ascendc",
    )
    model = training_model.deepseek_v41ForConditionalGeneration._build(config, materialize=False)

    assert model_builder.call_args.kwargs["ops"] == {"rotary_mul": "eager"}
    assert model.model_args.ops == {"rotary_mul": "eager", "partial_rope": "eager"}


@pytest.mark.parametrize("backend", ["eager", None])
def test_unknown_yaml_operator_rejected_by_turbo(monkeypatch, tmp_path, model_builder, backend):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"model": {
        "model_name_or_path": "local-model",
        "ops_aaaa": backend,
    }}), encoding="utf-8")
    args = ConfigManager(
        config_class=InferenceArguments,
        config_file_path=str(config_path),
        allow_cli_override=False,
    ).load_and_parse()

    with pytest.raises(ValueError, match="Unknown ops operator 'aaaa'"):
        training_model.deepseek_v41ForConditionalGeneration._build(args.model, materialize=False)
    assert model_builder.call_args.kwargs["ops"] == {"aaaa": backend}


@pytest.mark.parametrize("op_name,backend", [
    ("sparse_flash_mla", "unknown"),
    ("einsum", "unknown"),
    ("partial_rope", "unknown"),
    ("compressor", True),
])
def test_invalid_model_backends_rejected_by_turbo(model_builder, op_name, backend):
    config = ModelArguments(model_name_or_path="local-model", **{f"ops_{op_name}": backend})
    with pytest.raises(ValueError, match=f"ops.{op_name}"):
        training_model.deepseek_v41ForConditionalGeneration._build(config, materialize=False)


@pytest.mark.parametrize("config_class", [Arguments, InferenceArguments])
@pytest.mark.parametrize("op_name,backend", [
    ("compressor", "eager"),
    ("hf32_linear", "ascendc"),
    ("einsum", "deepgemm"),
    ("vision_flash_attention", "ascendc"),
    ("rope", "eager"),
    ("inplace_rope", "triton"),
    ("partial_rope", "ascendc"),
])
def test_model_backend_cli_overrides_yaml_null(monkeypatch, tmp_path, model_builder, config_class, op_name, backend):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"model": {
        "model_name_or_path": "local-model",
        f"ops_{op_name}": None,
    }}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["trainer", str(config_path), f"model.ops_{op_name}={backend}"])
    additional_args = {}
    if config_class is Arguments:
        data = yaml.safe_load((ROOT / CONFIGS[0][0]).read_text(encoding="utf-8"))["data"]
        additional_args["data"] = data
    args = ConfigManager(config_class=config_class, additional_args=additional_args).load_and_parse()

    assert getattr(args.model, f"ops_{op_name}") == backend
    assert not hasattr(args, "ops")

    model = training_model.deepseek_v41ForConditionalGeneration._build(args.model, materialize=False)
    assert model.model_args.ops[op_name] == backend


def test_model_backend_yaml_null_uses_turbo_defaults(monkeypatch, tmp_path, model_builder):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "model:\n  model_name_or_path: local-model\n"
        "  ops_compressor: null\n  ops_partial_rope: null\n",
        encoding="utf-8",
    )
    args = ConfigManager(
        config_class=InferenceArguments,
        config_file_path=str(config_path),
        allow_cli_override=False,
    ).load_and_parse()

    assert args.model.ops_compressor is None
    assert args.model.ops_partial_rope is None
    assert not hasattr(args, "ops")
    model = training_model.deepseek_v41ForConditionalGeneration._build(args.model, materialize=False)
    assert model.model_args.ops["compressor"] is None
    assert model.model_args.ops["partial_rope"] == "eager"
    assert model_builder.call_args.kwargs["ops"] == {"compressor": None, "partial_rope": None}
    assert args.model.ops_partial_rope is None


def test_cli_backend_requires_yaml_declaration(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model: {}\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["trainer", str(config_path), "model.ops_einsum=deepgemm"])

    with pytest.raises(ConfigValidationError, match="model.ops_einsum"):
        ConfigManager(config_class=InferenceArguments).load_and_parse()


@pytest.mark.parametrize("group_size", [1, 2])
@pytest.mark.parametrize("selections", [
    {},
    {"ops_inplace_rope": "eager", "ops_partial_rope": "eager", "ops_einsum": "eager"},
])
def test_bsnd_cp_group_binding(monkeypatch, model_builder, group_size, selections):
    group = object()
    config = ModelArguments(model_name_or_path="local-model", **selections)
    monkeypatch.setattr(training_model, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(training_model, "get_parallel_state", lambda: SimpleNamespace(
        get_kvallgather_group_size=lambda: group_size,
        get_kvallgather_group=lambda: group,
    ))

    model = training_model.deepseek_v41ForConditionalGeneration._build(config, materialize=False)
    if group_size > 1:
        model.set_context_parallel_group.assert_called_once_with(group)
    else:
        model.set_context_parallel_group.assert_not_called()
