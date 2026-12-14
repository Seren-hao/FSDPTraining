"""Training delegates packed collation, CP installation and slicing to Turbo."""

from types import SimpleNamespace

import pytest
import torch

from fsdp_training.data.datasets.deepseek_v41.data_collator import DataCollatorForDeepSeekV41
from fsdp_training.distributed.torch_parallelize import ParallelApplier
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs


class Processor:
    def __init__(self, args):
        self.model_args = args
        self.tokenizer = SimpleNamespace(pad_token_id=0)

    def __call__(self, *, text, **kwargs):
        ids = torch.tensor([[int(word) for word in text[0].split()]])
        return dict(
            input_ids=ids, attention_mask=torch.ones_like(ids), token_types=torch.full_like(ids, -1), images=[None]
        )


@pytest.mark.parametrize("layout", ["BSND", "TND"])
@pytest.mark.parametrize("shared_expert_overlap", [False, True])
@pytest.mark.parametrize("clipped_backend", ["eager", "ascendc", None])
def test_tnd_long_sequence_model_config_override(monkeypatch, layout, shared_expert_overlap, clipped_backend):
    from fsdp_training.models.deepseek_v41 import modeling_deepseekv41 as modeling
    from fsdp_training.params.model_args import ModelArguments

    args = ModelArgs()
    monkeypatch.setattr(modeling, "build_deepseek_v41_model_args", lambda **kwargs: args)
    monkeypatch.setattr(modeling.PreTrainedTokenizerFast, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(modeling, "prepare_deepseek_v41_tokenizer", lambda *args: False)
    monkeypatch.setattr(modeling, "print_rank", lambda *args, **kwargs: None)
    received = []

    def build(**kwargs):
        received.append(kwargs)
        return torch.nn.Module()

    monkeypatch.setattr(modeling, "build_deepseek_v41_model", build)
    monkeypatch.setattr(modeling, "is_parallel_state_initialized", lambda: False)
    options = dict(
        model_name_or_path="unused",
        neat_packing=layout == "TND",
        ops_sparse_flash_mla="ascendc",
        ops_clipped_swiglu=clipped_backend,
        ops_inplace_rope="eager",
        enable_shared_expert_overlap=shared_expert_overlap,
        enable_long_sequence_chunking=True,
        long_sequence_chunking_plan={"index_query_tile": 16, "attention_query_tile": 8},
    )
    modeling.deepseek_v41ForConditionalGeneration._build(ModelArguments(**options), materialize=False)
    assert received[0]["ops"] == {
        "sparse_flash_mla": "ascendc", "inplace_rope": "eager", "clipped_swiglu": clipped_backend,
    }
    assert "use_fused_clipped_swiglu" not in received[0]
    assert received[0]["context_parallel"] is (layout == "TND")
    assert received[0]["model_args"].enable_long_sequence_chunking is True
    assert received[0]["model_args"].enable_shared_expert_overlap is shared_expert_overlap
    assert received[0]["model_args"].long_sequence_chunking_plan.index_query_tile == 16
    assert received[0]["model_args"].long_sequence_chunking_plan.attention_query_tile == 8


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_images", [False, True])
@pytest.mark.parametrize("exchange_style", ["full_prefix", "halo_prefix"])
def test_collation_model_hook_chunk_loss_and_recompute(monkeypatch, tmp_path, packed, with_images, exchange_style):
    from unittest.mock import Mock
    from PIL import Image
    from fsdp_training.models.deepseek_v41 import modeling_deepseekv41 as modeling
    from fsdp_training.distributed import torch_parallelize
    from fsdp_training.features.apply_features import FeaturesApplier
    from fsdp_training.params.feature_args import FeatureArguments
    from fsdp_training.params.model_args import ModelArguments
    from fsdp_turbo.models.deepseek.deepseek_v41 import cp_attention
    from fsdp_turbo.models.deepseek.deepseek_v41.image_processor import ImageInput, image_token_types

    # The CPU integration test substitutes only the NPU-only TND attention kernel.
    monkeypatch.setattr(cp_attention, "indexed_sparse_attention", lambda query, *args, **kwargs: query)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, **kwargs: None)
    parallel_state = SimpleNamespace(get_kvallgather_group=lambda: None, get_kvallgather_group_size=lambda: 1)
    monkeypatch.setattr(modeling, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(modeling, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(torch_parallelize, "get_parallel_state", lambda: parallel_state)
    args = ModelArgs(
        max_seq_len=64, vocab_size=32, dim=8, moe_inter_dim=8,
        n_layers=2, n_mtp_layers=0, n_heads=2, head_dim=4, rope_head_dim=2,
        q_lora_rank=4, o_groups=1, o_lora_rank=4, window_size=4,
        compress_ratios=(2, 2), kv_source_layers=(0,), index_source_layers=(0,),
        index_n_heads=1, index_head_dim=4, index_topk=2,
        n_routed_experts=2, n_activated_experts=1, norm_eps=1e-6, swiglu_limit=10.0,
        vision_n_layers=1 if with_images else 0, vision_dim=8, vision_n_heads=2,
        vision_inter_dim=8, vision_patch_size=4, vision_downsample_ratio=1, vision_max_n_token=16,
    )
    monkeypatch.setattr(modeling, "build_deepseek_v41_model_args", lambda **kwargs: args)
    monkeypatch.setattr(modeling.PreTrainedTokenizerFast, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(modeling, "prepare_deepseek_v41_tokenizer", lambda *args: False)
    model = modeling.deepseek_v41ForConditionalGeneration._build(
        ModelArguments(model_name_or_path="unused", neat_packing=True, dtype="fp32",
                       tnd_exchange_style=exchange_style, ops_sparse_flash_mla="ascendc",
                       enable_long_sequence_chunking=True,
                       long_sequence_chunking_plan={"attention_query_tile": 4}),
        materialize=True,
    )
    runtime = model.tnd_context_parallel
    assert runtime.exchange_style == exchange_style
    # Parallel wrapping must keep the runtime installed by the builder.
    parallel = SimpleNamespace(kvallgather_parallel_size=2, ulysses_parallel_size=1, ring_attention_size=1)
    assert ParallelApplier(parallel, SimpleNamespace()).apply_cp_modules(model) is model
    assert model.tnd_context_parallel is runtime
    split = Mock(wraps=runtime.split_batch)
    monkeypatch.setattr(runtime, "split_batch", split)

    class ImageProcessor(Processor):
        def __call__(self, *, text, images=None, **kwargs):
            result = super().__call__(text=text)
            records = []
            for index, image in enumerate(images or []):
                assert image.size == (8, 8)
                records.append(ImageInput(index * 8, torch.ones(4, 3, 4, 4), 2, 2, image_token_types(2, 2)))
            if records:
                image_types = torch.cat([image.types for image in records]).reshape(1, -1)
                result["input_ids"] = torch.cat([torch.zeros_like(image_types), result["input_ids"]], dim=1)
                result["attention_mask"] = torch.ones_like(result["input_ids"])
                result["token_types"] = torch.cat([image_types, result["token_types"]], dim=1)
                result["images"] = [records]
            return result

    dataset_param = SimpleNamespace(
        attr=SimpleNamespace(images="images"),
        basic_parameters=SimpleNamespace(neat_packing=True, cutoff_len=64),
    )
    collate = DataCollatorForDeepSeekV41(
        processor=ImageProcessor(args), model=model, dataset_param=dataset_param,
        ignore_pad_token_for_loss=False,
    )
    documents = [{"text": "1 2 3 4 5"}]
    if packed:
        documents.append({"text": "6 7 8 9"})
    if with_images:
        image_path = tmp_path / "image.png"
        Image.new("RGB", (8, 8)).save(image_path)
        for document in documents:
            document["images"] = [str(image_path), str(image_path)]
    batch = collate([{"documents": documents}])
    lengths = [22, 20] if with_images else [6, 4]
    expected_ends = [lengths[0], sum(lengths)] if packed else [lengths[0]]
    assert batch["actual_seq_len"].tolist() == expected_ends
    assert batch["labels"][0, lengths[0] - 1] == -100
    if with_images:
        assert len(batch["images"][0]) == 2 * len(documents)
        assert [image.start for image in batch["images"][0]] == ([0, 8, 22, 30] if packed else [0, 8])
        assert batch["labels"][batch["token_types"] >= 0].eq(-100).all()
    original_input_ids = batch["input_ids"].clone()
    results = []
    for optimized in (False, True):
        if optimized:
            applier = FeaturesApplier(FeatureArguments(
                enable_chunk_loss=True,
                chunkloss_plan={"apply_module": "model.head", "chunk_size": 3, "impl_type": "legacy"},
                recompute=True,
                recompute_plan={"apply_modules": ["model.layers.{*}"], "flatten_inputs": True},
            ))
            applier.apply_chunkloss(model)
            applier.apply_recompute_models(model)
        output = model(**batch)
        assert torch.isfinite(output.loss)
        assert (output.logits is None) is optimized
        output.loss.backward()
        results.append((output.loss.detach().clone(), {
            name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None
        }))
        model.zero_grad(set_to_none=True)
    assert split.call_count == 2
    assert runtime.plan.cu_ends == (0, *expected_ends)
    torch.testing.assert_close(batch["input_ids"], original_input_ids)
    torch.testing.assert_close(results[0][0], results[1][0], atol=1e-6, rtol=1e-5)
    assert results[0][1].keys() == results[1][1].keys()
    for name in results[0][1]:
        torch.testing.assert_close(results[0][1][name], results[1][1][name], atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("ignore_pad", [False, True])
def test_bsnd_collation_retains_dynamic_padding(monkeypatch, cp_size, ignore_pad):
    from fsdp_training.data.datasets.deepseek_v41 import data_collator

    monkeypatch.setattr(data_collator, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(
        data_collator, "get_parallel_state", lambda: SimpleNamespace(get_kvallgather_group_size=lambda: cp_size)
    )
    args = ModelArgs(max_seq_len=32, n_layers=2, compress_ratios=(2, 2))
    collate = DataCollatorForDeepSeekV41(
        processor=Processor(args), max_seq_length=32, ignore_pad_token_for_loss=ignore_pad
    )
    batch = collate([{"text": "1 2 3 4 5"}])
    # BSND keeps dynamic padding; TND's pack limit must not pad BSND to cutoff_len.
    assert batch["input_ids"].shape == (1, 5 if cp_size == 1 else 8)
    assert batch.get("actual_seq_len") is None
    assert batch["attention_mask"].sum().item() == 5
    torch.testing.assert_close(batch["labels"][0, :5], torch.arange(1, 6))
    assert (batch["labels"][0, 5:] == (-100 if ignore_pad else 0)).all()


@pytest.mark.parametrize("packed", [False, True])
def test_dataset_preserves_normalized_image_documents(monkeypatch, packed):
    from datasets import Dataset
    from fsdp_training.data.datasets.deepseek_v41 import dataset

    documents = [
        {"messages": [{"from": "human", "value": "first"}], "images": ["first.png"]},
        {"messages": [{"from": "bot", "value": "second"}], "images": ["second.png"]},
    ]
    records = Dataset.from_list([{"documents": documents}] if packed else documents)
    monkeypatch.setattr(dataset, "load_dataset", lambda *args, **kwargs: records)
    loaded = dataset.load_deepseek_v41_dataset(
        {"dataset": "unused", "neat_packing": True},
        {},
        {"attr": {"images": "images", "role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "bot"}},
    )
    normalized = loaded[0]["documents"] if packed else list(loaded)
    assert normalized[0] == {"messages": [{"role": "user", "content": "first"}], "images": ["first.png"]}
    assert normalized[1] == {"messages": [{"role": "assistant", "content": "second"}], "images": ["second.png"]}


def test_neat_packing_with_real_image_processor(monkeypatch, tmp_path):
    from PIL import Image
    from datasets import Dataset
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from fsdp_training.data.datasets.deepseek_v41 import dataset, data_collator
    from fsdp_turbo.models.deepseek.deepseek_v41.processor import DeepSeekV41Processor, IMAGE_TOKEN

    backend = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, IMAGE_TOKEN: 2, "hello": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
    tokenizer.add_special_tokens({"additional_special_tokens": [IMAGE_TOKEN]})
    args = ModelArgs(max_seq_len=128, n_layers=2, compress_ratios=(2, 2), image_token_id=2,
                     vision_n_layers=1, vision_patch_size=4, vision_downsample_ratio=1, vision_max_n_token=16)
    processor = DeepSeekV41Processor(tokenizer, args)
    image_path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(image_path)
    document = {"messages": [{"role": "user", "content": "<image> hello <image>"},
                              {"role": "assistant", "content": "hello"}],
                "images": [str(image_path), str(image_path)]}
    records = Dataset.from_list([{"documents": [document, document]}])
    monkeypatch.setattr(dataset, "load_dataset", lambda *args, **kwargs: records)
    monkeypatch.setattr(data_collator, "is_parallel_state_initialized", lambda: False)
    normalized = dataset.load_deepseek_v41_dataset(
        {"dataset": "unused", "neat_packing": True}, {}, {"attr": {"images": "images"}},
    )
    params = SimpleNamespace(attr=SimpleNamespace(images="images"),
                             basic_parameters=SimpleNamespace(neat_packing=True, cutoff_len=128))
    collator = DataCollatorForDeepSeekV41(processor=processor, dataset_param=params)
    batch = collator([normalized[0]])
    assert batch["sfa_layout"] == "TND"
    ends = batch["actual_seq_len"].tolist()
    assert len(ends) == 2 and ends[1] == 2 * ends[0] <= 128
    assert ends[0] % 2 == 0
    images = batch["images"][0]
    assert len(images) == 4
    assert images[2].start == images[0].start + ends[0]
    assert images[3].start == images[1].start + ends[0]
    assert batch["labels"][batch["token_types"] >= 0].eq(-100).all()
    assert batch["labels"][~batch["attention_mask"].bool()].eq(-100).all()
    assert batch["position_ids"][0, ends[0]].item() == 0


@pytest.mark.parametrize(
    "filename,world_size,layout",
    [
        ("config_1m_16p_A5_bf16.yaml", 16, "TND"),
    ],
)
def test_target_configuration_parses(monkeypatch, filename, world_size, layout):
    from pathlib import Path
    from fsdp_training.config.config_manager import ConfigManager
    from fsdp_training.distributed import torch_parallelize
    from fsdp_training.params.model_args import ModelArguments
    from fsdp_turbo.models.deepseek.deepseek_v41.adapter import DeepseekV41ForCausalLMAdapter

    monkeypatch.setattr(ModelArguments, "_dynamic_fields_info", ModelArguments._dynamic_fields_info.copy())
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    repo_root = Path(__file__).resolve().parents[2]
    path = repo_root / "tests/poc/deepseek_v41" / filename
    config = ConfigManager(config_file_path=str(path), allow_cli_override=False).load_and_parse()
    assert bool(getattr(config.model, "neat_packing", False)) is (layout == "TND")
    assert config.parallel.kvallgather_parallel_size == world_size
    assert config.parallel.fully_shard_parallel_size == world_size
    if layout == "TND":
        assert config.data.dataset_param.basic_parameters.neat_packing is True
        assert config.data.dataset_param.attr.images == "images"
        assert config.model.tnd_exchange_style == "halo_prefix"
        assert config.features.recompute_plan.apply_modules == ["model.layers.{*}"]
        scope, = config.features.recompute_plan.op_replay_scopes
        assert scope.apply_modules == ["model.layers.{*}.attn"]
        assert scope.cache_ops == [
            "cann_ops_transformer.quant_lightning_indexer.default",
            "cann_ops_transformer.quant_lightning_indexer.candidate",
            "cann_ops_transformer.quant_sparse_lightning_indexer.default",
        ]
        assert config.model.ops_quant_lightning_indexer_v2 == "ascendc"
        assert config.model.ops_quant_sparse_lightning_indexer == "ascendc"
        assert config.model.ops_engram_gate == "pypto"
        assert scope.save_rng is False
        from fsdp_training.models.deepseek_v41 import modeling_deepseekv41 as modeling
        from fsdp_turbo.models.deepseek.deepseek_v41 import adapter as turbo_adapter

        # Exercise the public Turbo builder signature without allocating the 1M model.
        def build_backbone(model_args, **kwargs):
            model = torch.nn.Module()
            model.model_args = model_args
            return model

        monkeypatch.setattr(turbo_adapter, "_build_deepseek_v41_model", build_backbone)
        monkeypatch.setattr(modeling.PreTrainedTokenizerFast, "from_pretrained", lambda *args, **kwargs: object())
        monkeypatch.setattr(modeling, "prepare_deepseek_v41_tokenizer", lambda *args: False)
        monkeypatch.setattr(modeling, "is_parallel_state_initialized", lambda: False)
        monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cpu"))
        original_config = config.model.to_dict()
        model = modeling.deepseek_v41ForConditionalGeneration._build(config.model, materialize=False)
        assert model.model_args.max_seq_len == config.data.dataset_param.basic_parameters.cutoff_len == 1048576
        assert model.model_args.n_layers == 4 and model.model_args.n_routed_experts == 32
        assert model.model_args.ops["quant_lightning_indexer_v2"] == "ascendc"
        assert model.model_args.ops["quant_sparse_lightning_indexer"] == "ascendc"
        assert model.model_args.ops["engram_gate"] == "pypto"
        assert model.model_args.ops["clipped_swiglu"] == "ascendc"
        assert not hasattr(model.model_args, "use_fused_clipped_swiglu")
        assert config.model.to_dict() == original_config
    assert (repo_root / config.model.config_path).is_file()
    assert config.model.ops_sparse_flash_mla == "ascendc"
    assert config.model.ops_clipped_swiglu == "ascendc"
    assert config.model.ops_mhc_pre_sinkhorn_premix == "ascendc"
    assert config.model.ops_mhc_post == "ascendc"
    assert not hasattr(config.model, "ops")
    assert config.features.loss_cfg.loss_type == "raw"
    if layout == "BSND":
        # Exercise the real YAML's feature config and adapter CP binding, without allocating weights.
        group = object()
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: world_size)
        monkeypatch.setattr(torch_parallelize, "get_parallel_state", lambda: SimpleNamespace(
            get_cp_group=lambda: group, get_ulysses_group=lambda: None,
        ))
        model = DeepseekV41ForCausalLMAdapter(torch.nn.Module(), ModelArgs())
        applier = ParallelApplier(config.parallel, config.training, config.features)
        assert applier.apply_cp_modules(model) is model
        assert model._kv_cp_group is group


@pytest.mark.parametrize("kv_size,ulysses_size", [(2, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("loss_type,aux_coef,allowed", [
    ("raw", 0.0, True),
    ("default", 0.0, True),
    ("per_token_loss", 0.0, False),
    ("per_sample_loss", 0.0, False),
    ("raw", 0.1, False),
    ("default", 0.1, False),
])
def test_cp_loss_validation(
    monkeypatch, kv_size, ulysses_size, loss_type, aux_coef, allowed,
):
    from unittest.mock import Mock
    from fsdp_training.distributed import torch_parallelize

    group = object()
    ulysses_group = object()
    monkeypatch.setattr(torch_parallelize, "get_parallel_state", lambda: SimpleNamespace(
        get_cp_group=lambda: group, get_ulysses_group=lambda: ulysses_group,
    ))
    model = SimpleNamespace(configure_context_parallel=Mock())
    parallel = SimpleNamespace(
        kvallgather_parallel_size=kv_size, ulysses_parallel_size=ulysses_size,
        ring_attention_size=1, tensor_parallel_size=1,
    )
    features = SimpleNamespace(loss_cfg=SimpleNamespace(loss_type=loss_type, router_aux_loss_coef=aux_coef))
    applier = ParallelApplier(parallel, SimpleNamespace(), features)
    if allowed:
        assert applier.apply_cp_modules(model) is model
        model.configure_context_parallel.assert_called_once_with(cp_group=group, ulysses_group=ulysses_group)
    else:
        with pytest.raises(NotImplementedError, match="Turbo CP requires default or raw loss"):
            applier.apply_cp_modules(model)
        model.configure_context_parallel.assert_not_called()
