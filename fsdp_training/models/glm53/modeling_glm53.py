# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""FSDPTraining adapter for the native Turbo GLM53 model."""

import math

import torch
from transformers import GlmMoeDsaConfig

from fsdp_turbo.memory.chunk_loss.chunk_loss import ChunkLoss, calculate_lm_loss
from fsdp_turbo.models.glm.glm53 import Glm53ForCausalLM
from fsdp_turbo.models.glm.glm53.modeling_glm53 import Glm53CausalLMOutput

from fsdp_training.params.feature_args import ChunkLossPlanConfig, FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.register import model_register


@model_register.register("glm53")
class Glm53TrainingModel(Glm53ForCausalLM):
    """Use the native decoder with Training's configuration and batch contracts."""

    _chunk_loss_size: int | None = None

    @staticmethod
    def overwrite_transformer_config(
        config: GlmMoeDsaConfig, model_args: ModelArguments, _features: FeatureArguments
    ) -> GlmMoeDsaConfig:
        """Set training-only model options before ModelHub builds on meta."""
        coefficient = getattr(model_args, "indexer_loss_coeff", 0.0)
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("model.indexer_loss_coeff must be finite and non-negative.")
        config.indexer_loss_coeff = coefficient
        config.use_cache = False
        return config

    def configure_gradient_accumulation(self, steps: int) -> None:
        """Normalize the attached Indexer KL gradient with the trainer's accumulation factor."""
        for layer in self.model.layers:
            layer.self_attn.indexer_backward_scale = 1.0 / steps

    def configure_chunk_loss(self, plan: ChunkLossPlanConfig) -> None:
        """Enable sequence chunks on the native head without replacing its forward."""
        if plan.apply_module != "lm_head" or plan.impl_type != "legacy" or not plan.chunk_size or plan.chunk_size < 0:
            raise ValueError("GLM53 ChunkLoss requires lm_head, legacy, and a positive chunk size.")
        self._chunk_loss_size = plan.chunk_size

    @torch.no_grad()
    def _init_weights(self, module: torch.nn.Module) -> None:
        # Quantized experts retain fused projection weights after conversion.
        if (
            getattr(module, "_quant_config", None) is not None
            and hasattr(module, "gate_up_proj")
            and hasattr(module, "down_proj")
        ):
            torch.nn.init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            torch.nn.init.normal_(module.down_proj, std=self.config.initializer_range)
        else:
            super()._init_weights(module)

    def forward(
        self, input_ids: torch.Tensor | None = None, labels: torch.Tensor | None = None, **kwargs: object
    ) -> Glm53CausalLMOutput:
        """Compute the token mean from the indexed dataset's already-shifted labels."""
        if labels is None:
            return super().forward(input_ids=input_ids, **kwargs)

        normalizer = labels.ne(-100).sum().clamp_min(1)
        chunk_size = self._chunk_loss_size
        if chunk_size is None:
            def loss_context(hidden, weight, bias):
                return calculate_lm_loss(
                    hidden, weight, bias, shift_labels=labels, alpha=normalizer, reduction="sum"
                )[0]
        else:
            chunks = [
                {"shift_labels": part, "alpha": normalizer, "reduction": "sum"}
                for part in labels.split(chunk_size, dim=1)
            ]

            def loss_context(hidden, weight, bias):
                return ChunkLoss.apply(hidden, weight, bias, calculate_lm_loss, chunks, chunk_size)

        return super().forward(input_ids=input_ids, loss_ctx=loss_context, **kwargs)
