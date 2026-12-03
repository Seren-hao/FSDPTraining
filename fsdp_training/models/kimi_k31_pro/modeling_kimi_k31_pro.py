# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Register Turbo's Kimi K3.1 Pro training model and map Training arguments."""

from copy import deepcopy

import torch

from transformers import AutoConfig

from fsdp_turbo.memory.recompute.recompute import register_replay_context
from fsdp_turbo.models.kimi.kimi_k31_pro.adapter import KimiK31ProTrainingModel, kimi_k31_pro_dsa_loss_replay_context
from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig
from fsdp_turbo.models.kimi.kimi_k31_pro.modeling_kimi_linear import KimiMoEGate
from fsdp_turbo.utils.model import set_attn_implementation

from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.register import model_register


class _KimiK31Config(KimiK31ProConfig):
    """Keep the model_type stored in official Kimi K3.1 Pro checkpoints."""

    model_type = "kimi_k31"

    def __init__(self, **kwargs):
        # Transformers generates an initializer for subclasses without one.
        # Keep the parent's conversion of nested config dictionaries.
        super().__init__(**kwargs)


for config_class in (KimiK31ProConfig, _KimiK31Config):
    AutoConfig.register(config_class.model_type, config_class, exist_ok=True)
register_replay_context(kimi_k31_pro_dsa_loss_replay_context)


@model_register.register("kimi_k31_pro")
class KimiK31ProForConditionalGeneration(KimiK31ProTrainingModel):
    """Adapt the shared Kimi K3.1 Pro training model to Training's model hub."""

    def __init__(self, config: KimiK31ProConfig) -> None:
        """Exclude unused weights from Training optimizer state while keeping checkpoints compatible."""
        self._building_model = True
        super().__init__(config)
        self._building_model = False
        first_layer = self.language_model.model.layers[0]
        if first_layer.use_attn_residuals:
            # No earlier residual block exists at the first attention operation.
            # These weights are never read, so Adam must not expect their state.
            first_layer.self_attention_res_norm.requires_grad_(False)
            first_layer.self_attention_res_proj.requires_grad_(False)
        for module in self.modules():
            if isinstance(module, KimiMoEGate):
                # Correction bias affects discrete expert choice, not router scores.
                module.e_score_correction_bias.requires_grad_(False)

    def init_weights(self) -> None:
        # HF also calls init_weights from post_init while the model is being built.
        if self._building_model:
            super().init_weights()
        else:
            self.init_sharded_weights()

    def forward(self, input_ids=None, pixel_values=None, grid_thws=None, labels=None, **kwargs):
        """Pass LF's pre-expanded image positions through Turbo's embedding input."""
        if pixel_values is not None and len(pixel_values):
            images = self.mm_projector(self._extract_image_features(pixel_values, grid_thws))
            features = torch.cat(images, dim=0)
            slots = input_ids.eq(self.config.media_placeholder_token_id)
            if slots.sum().item() != features.shape[0]:
                raise ValueError("Pre-expanded media slots must match the number of image features.")
            embeddings = self.get_input_embeddings()(input_ids)
            kwargs["inputs_embeds"] = embeddings.masked_scatter(slots.unsqueeze(-1), features.to(embeddings.dtype))
            if labels is not None:
                labels = labels.masked_fill(slots, self.config.ignore_index)
            pixel_values = None
        return super().forward(input_ids=input_ids, pixel_values=pixel_values, grid_thws=grid_thws,
                               labels=labels, **kwargs)

    @staticmethod
    def overwrite_transformer_config(
        transformer_config: KimiK31ProConfig,
        model_args: ModelArguments,
        feature_args: FeatureArguments,
    ) -> KimiK31ProConfig:
        """Map Training choices without modifying the shared architecture object."""
        if feature_args.loss_cfg.loss_type != "raw":
            raise ValueError("Kimi K3.1 Pro currently requires loss_type='raw'; chunk loss is not integrated.")
        if feature_args.loss_cfg.router_aux_loss_coef != 0:
            raise ValueError("Kimi K3.1 Pro uses DSA KL, not router auxiliary loss; set router_aux_loss_coef=0.")
        config = deepcopy(transformer_config)
        # Keep the source JSON intact; this path builds ordinary floating-point weights.
        for component in (config, config.text_config):
            component.__dict__.pop("quantization_config", None)
        config.use_cache = False
        implementation = getattr(model_args, "attn_implementation", None)
        if implementation is not None:
            set_attn_implementation(config, implementation)
        config.text_config.use_cache = False
        config.text_config.use_grouped_expert_matmul = getattr(model_args, "use_grouped_expert_matmul", False)
        return config


__all__ = ["KimiK31ProForConditionalGeneration"]
