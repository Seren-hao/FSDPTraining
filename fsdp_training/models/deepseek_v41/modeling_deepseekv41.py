# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Registered model entry for DeepSeek-V4.1-Flash.

Routes model construction through :class:`fsdp_training.models.modelhub.ModelHub`
via ``model_id: deepseek_v41``. ``from_pretrained`` initializes weights before
FSDP2 sharding; ``_from_config`` builds on meta and initializes after sharding.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial
from types import MethodType

import torch
from transformers import PreTrainedTokenizerFast

from fsdp_training.log import print_rank
from fsdp_training.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from fsdp_training.models.base_model import BaseModel
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.dtype import get_dtype
from fsdp_training.utils.register import model_register

from fsdp_turbo.models.deepseek.deepseek_v41.adapter import (
    DeepseekV41ForCausalLMAdapter,
    build_deepseek_v41_model,
    build_deepseek_v41_model_args,
    initialize_deepseek_v41_model,
    prepare_deepseek_v41_model_for_fsdp,
)
from fsdp_turbo.models.deepseek.deepseek_v41.processor import (
    prepare_deepseek_v41_tokenizer,
)

logger = logging.getLogger(__name__)


def _apply_preserving_host_engram_weight(module, fn, recurse=True):
    """Keep the materialized CPU table and its ElasticBuffer storage reference."""
    weight = module._parameters.get("weight")
    if weight is None or weight.is_meta:
        return type(module)._apply(module, fn, recurse=recurse)

    # Trainer materializes meta parameters through Module._apply after FSDP.
    # Engram has already initialized its CPU shard at that point. Exclude it
    # so empty_like cannot replace its values, device, or registered storage.
    # Other parameters, buffers, and children still follow the normal path.
    module._parameters.pop("weight")
    try:
        return type(module)._apply(module, fn, recurse=recurse)
    finally:
        # Restore the exact Parameter, including its Host checkpoint metadata.
        module._parameters["weight"] = weight


@model_register.register("deepseek_v41")
class deepseek_v41ForConditionalGeneration(DeepseekV41ForCausalLMAdapter, BaseModel):
    """Registered builder facade.

    The class itself is never instantiated: :meth:`ModelHub._build_custom_model`
    calls the classmethods below, which return the adapter produced by
    :func:`build_deepseek_v41_model`. Inheriting from the adapter keeps the
    ``nn.Module`` lineage and :class:`BaseModel` supplies the loading contract.
    """

    @classmethod
    def _build(
        cls,
        config: ModelArguments,
        *,
        materialize: bool,
    ) -> DeepseekV41ForCausalLMAdapter:
        if any(getattr(config, key, None) is not None for key in ("chunk_loss", "chunk_loss_size")):
            raise ValueError(
                "DeepSeek chunk loss is configured through features.enable_chunk_loss and "
                "features.chunkloss_plan; remove model.chunk_loss/model.chunk_loss_size."
            )

        tokenizer_path = getattr(config, "tokenizer_name_or_path", None) or getattr(
            config, "model_name_or_path", None
        )
        if not tokenizer_path:
            raise ValueError(
                "deepseek_v41 requires `model_name_or_path` to point to a model "
                "directory containing config.json and tokenizer files, or an "
                "explicit `tokenizer_name_or_path`."
            )
        print_rank(logger.info, "> Building DeepSeek-V4.1-Flash reference model...")
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)

        config_path = getattr(config, "config_path", None)
        model_config_source = getattr(config, "model_name_or_path", None)
        if config_path:
            # An explicit architecture JSON takes precedence; model_name_or_path
            # remains the checkpoint/tokenizer directory.
            model_args = build_deepseek_v41_model_args(config_path=config_path)
        else:
            model_args = build_deepseek_v41_model_args(model_name_or_path=model_config_source or tokenizer_path)
        model_args = replace(
            model_args,
            enable_shared_expert_overlap=getattr(config, "enable_shared_expert_overlap", False),
            enable_long_sequence_chunking=getattr(
                config, "enable_long_sequence_chunking", model_args.enable_long_sequence_chunking
            ),
            long_sequence_chunking_plan=getattr(
                config, "long_sequence_chunking_plan", model_args.long_sequence_chunking_plan
            ),
        )
        enable_engram = getattr(config, "enable_engram", True)
        if prepare_deepseek_v41_tokenizer(tokenizer, model_args) or not enable_engram:
            # Synthetic validation vocab added reserved tokens, or Engram is
            # explicitly disabled: host-offload Engram needs EP>1, so drop its
            # layer ids to run the first smoke loss without sharding it.
            model_args = replace(model_args, engram_layer_ids=(), engram_num_embeddings=())
        ops = {
            name.removeprefix("ops_"): value
            for name, value in config.to_dict().items()
            if name.startswith("ops_")
        }
        # Map legacy Training configs to Turbo's operator selection.
        if hasattr(config, "engram_gate_impl"):
            ops.setdefault("engram_gate", config.engram_gate_impl)
        # Packed TND needs the CP attention classes even at cp1; the data side
        # enables packing through the same switch.
        context_parallel = bool(getattr(config, "neat_packing", False))
        model = build_deepseek_v41_model(
            model_args=model_args,
            tokenizer=tokenizer,
            engram_storage_backend=getattr(config, "engram_storage_backend", "host_offload"),
            ops=ops,
            use_fused_clipped_swiglu=getattr(config, "use_fused_clipped_swiglu", False),
            use_tnd_vision_flash_attn=getattr(config, "use_tnd_vision_flash_attn", False),
            head_compute_dtype=getattr(config, "head_compute_dtype", "fp32"),
            context_parallel=context_parallel,
        )

        if is_parallel_state_initialized():
            parallel_state = get_parallel_state()
            group = parallel_state.get_kvallgather_group()
            if context_parallel:
                from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import (
                    install_tnd_context_parallel,
                    split_tnd_batch,
                )

                install_tnd_context_parallel(model, group, config)

                def split_packed_tnd(module, args, kwargs):
                    """Keep only this rank's compression-aligned segment of a packed stream."""
                    split = split_tnd_batch(module, kwargs)
                    return args, (kwargs if split is None else split)

                model.register_forward_pre_hook(split_packed_tnd, with_kwargs=True)
            elif parallel_state.get_kvallgather_group_size() > 1:
                # Turbo owns DeepSeek attention and CP loss. Bind its native
                # KV-AllGather group before FSDP wraps the model.
                model.set_context_parallel_group(group)
        configured_dtype = getattr(config, "dtype", None)
        if isinstance(configured_dtype, str):
            configured_dtype = configured_dtype.strip().lower()
        # Match ModelHub's "auto" FP32 policy before FSDP materialization.
        parameter_dtype = get_dtype(
            "fp32" if configured_dtype == "auto" else configured_dtype or "bf16"
        )
        if materialize:
            model = prepare_deepseek_v41_model_for_fsdp(
                model,
                device=torch.accelerator.current_accelerator(),
                parameter_dtype=parameter_dtype,
            )

            print_rank(logger.info, "> Initializing DeepSeek-V4.1 parameters...")
            initialize_deepseek_v41_model(model, device=torch.accelerator.current_accelerator())
        else:
            # FSDP requires a uniform original parameter dtype. Casting meta
            # parameters does not allocate storage and leaves complex RoPE buffers intact.
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.is_floating_point():
                        parameter.data = parameter.data.to(dtype=parameter_dtype)
            # Protect only this model's Host tables. ParallelApplier still owns
            # their EP sharding, CPU initialization, and FSDP exclusion.
            for module in model.modules():
                if getattr(module, "uses_host_offload", False):
                    module._apply = MethodType(_apply_preserving_host_engram_weight, module)
            # The shared initializer calls model.init_weights() after FSDP sharding.
            # Turbo materializes any remaining meta shards and skips initialized Host tables.
            model.init_weights = partial(
                initialize_deepseek_v41_model, model, device=torch.accelerator.current_accelerator()
            )

        # The data pipeline reuses the prepared tokenizer; the adapter already
        # keeps the final model_args as ``self.model_args``.
        model.tokenizer = tokenizer
        return model

    @classmethod
    def from_pretrained(cls, config: ModelArguments) -> DeepseekV41ForCausalLMAdapter:
        return cls._build(config, materialize=True)

    @classmethod
    def _from_config(cls, config: ModelArguments) -> "BaseModel":
        # ModelHub calls this inside accelerate.init_empty_weights(). Trainer
        # materializes the FSDP shards, then initializes or loads their weights.
        return cls._build(config, materialize=False)


__all__ = ["deepseek_v41ForConditionalGeneration"]
