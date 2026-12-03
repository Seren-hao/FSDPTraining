# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Register Turbo Kimi K3 for the native Training lifecycle."""

from copy import deepcopy

import torch
from fsdp_training.utils.import_utils import require_fsdp_turbo

require_fsdp_turbo("Kimi K3 model (model.model_id: kimi_k3)")
from fsdp_turbo.models.kimi.kimi_k3 import register_kimi_k3
from fsdp_turbo.models.kimi.kimi_k3.configuration_kimi_k3 import KimiK3Config
from fsdp_turbo.models.kimi.kimi_k3.modeling_kimi_k3 import (
    KimiK3ForConditionalGeneration as TurboKimiK3ForConditionalGeneration,
)
from fsdp_turbo.models.kimi.kimi_k3.modeling_kimi_linear import (
    KimiDeltaAttention, KimiK_3_MoeRMSNormGated, KimiMoEGate, KimiRMSNorm,
)
from fsdp_turbo.utils.model import init_submodule_weights

from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.register import model_register

register_kimi_k3()


@model_register.register("kimi_k3")
class KimiK3ForConditionalGeneration(TurboKimiK3ForConditionalGeneration):
    """Reuse Turbo computation with Training config and post-shard initialization."""

    def __init__(self, config: KimiK3Config):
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

    @staticmethod
    def overwrite_transformer_config(
        transformer_config: KimiK3Config,
        model_args: ModelArguments,
        feature_args: FeatureArguments,
    ) -> KimiK3Config:
        """Forward model-specific options without changing the source config."""
        if feature_args.loss_cfg.loss_type != "raw" or feature_args.loss_cfg.router_aux_loss_coef:
            raise ValueError("Kimi K3 requires loss_type: raw and router_aux_loss_coef: 0.")
        config = deepcopy(transformer_config)
        config.text_config.__dict__.pop("quantization_config", None)
        config.text_config.use_cache = False
        config.text_config._attn_implementation = model_args.attn_implementation
        config.vision_config._attn_implementation = model_args.attn_implementation
        config.text_config.use_grouped_expert_matmul = getattr(model_args, "use_grouped_expert_matmul", True)
        config.text_config.use_eager_situ_glu = getattr(model_args, "use_eager_situ_glu", False)
        return config

    def forward(self, input_ids=None, pixel_values=None, grid_thws=None, labels=None, **kwargs):
        """Pass LF's pre-expanded image positions through Turbo's embedding input."""
        if kwargs.get("cu_seqlens") is not None:
            raise ValueError("Kimi K3 Training does not yet support packed cu_seqlens; set packing: false.")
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

    @torch.no_grad()
    def init_weights(self):
        """Initialize all materialized shards, including non-Linear Kimi parameters."""
        if getattr(self, "_building_model", True):
            return super().init_weights()
        for module in self.modules():
            reset = getattr(module, "reset_parameters", None)
            if callable(reset):
                reset()
        self.language_model.apply(self.language_model._init_weights)
        init_submodule_weights(self.vision_tower)
        init_submodule_weights(self.mm_projector)
        for module in self.modules():
            if isinstance(module, (KimiRMSNorm, KimiK_3_MoeRMSNormGated)):
                torch.nn.init.ones_(module.weight)
            elif isinstance(module, KimiDeltaAttention):
                torch.nn.init.uniform_(module.A_log, 1, 16)
                module.A_log.log_()
                torch.nn.init.zeros_(module.dt_bias)
            elif isinstance(module, KimiMoEGate):
                torch.nn.init.normal_(module.weight, std=self.config.text_config.initializer_range)
                torch.nn.init.zeros_(module.e_score_correction_bias)
