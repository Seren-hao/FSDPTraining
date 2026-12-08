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
"""Register the Turbo DeepSeek-V4 model using the Training builder lifecycle."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

from fsdp_training.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from fsdp_training.log import print_rank
from fsdp_training.models.base_model import BaseModel
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.dtype import get_dtype
from fsdp_training.utils.register import model_register
from fsdp_turbo.models.deepseek.deepseek_v4.adapter import (
    DeepseekV4ForCausalLMAdapter,
    build_deepseek_v4_model,
    build_deepseek_v4_model_args,
    materialize_deepseek_v4_model,
    prepare_deepseek_v4_model_for_fsdp,
)

logger = logging.getLogger(__name__)


@model_register.register("deepseek_v4")
class DeepseekV4ForConditionalGeneration(DeepseekV4ForCausalLMAdapter, BaseModel):
    """Use the Turbo adapter and Training's existing model initialization hooks."""

    @classmethod
    def overwrite_transformer_config(cls, transformer_config, model_args, feature_args) -> ModelArguments:
        """ModelHub's HF-config branch must pass the Training builder its model arguments."""
        if feature_args.loss_cfg.loss_type != "raw":
            raise ValueError("DeepSeek-V4 currently requires loss_cfg.loss_type=raw.")
        return model_args

    @classmethod
    def _build(cls, config: ModelArguments, *, materialize: bool) -> "DeepseekV4ForConditionalGeneration":
        tokenizer_path = getattr(config, "tokenizer_name_or_path", None) or getattr(
            config, "model_name_or_path", None
        )
        if not tokenizer_path:
            raise ValueError("deepseek_v4 requires a model or tokenizer directory.")
        print_rank(logger.info, "> Building DeepSeek-V4 from FSDPTurbo deepseek_v4...")
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)
        config_path = getattr(config, "config_path", None)
        if config_path:
            with Path(config_path).open(encoding="utf-8") as handle:
                model_args = DeepseekV4Config.from_dict(json.load(handle))
            print_rank(
                logger.info,
                f"> DeepSeek-V4 config {config_path}: {model_args.num_hidden_layers} backbone layers, "
                f"{model_args.n_routed_experts} routed experts, {model_args.num_nextn_predict_layers} MTP layers",
            )
        else:
            model_args = build_deepseek_v4_model_args()
        for name in ("use_sparse_flash_attn", "use_fused_lightning_indexer"):
            value = getattr(config, name, None)
            if value is not None:
                if not isinstance(value, bool):
                    raise ValueError(f"model.{name} must be a YAML boolean.")
                setattr(model_args, name, value)
        coeff = getattr(config, "indexer_loss_coeff", None)
        if coeff is not None:
            if type(coeff) not in (int, float) or not math.isfinite(coeff) or coeff < 0:
                raise ValueError("model.indexer_loss_coeff must be a finite non-negative number.")
            model_args.indexer_loss_coeff = float(coeff)
        print_rank(
            logger.info,
            "> DeepSeek-V4 attention options: "
            f"use_sparse_flash_attn={getattr(model_args, 'use_sparse_flash_attn', False)}, "
            f"use_fused_lightning_indexer={getattr(model_args, 'use_fused_lightning_indexer', False)}, "
            f"indexer_loss_coeff={getattr(model_args, 'indexer_loss_coeff', 0.0)}",
        )
        # Training has no V4 CP installer yet; do not silently run a split input.
        if is_parallel_state_initialized() and get_parallel_state().get_cp_group_size() > 1:
            raise NotImplementedError("Training DeepSeek-V4 currently requires CP=1.")
        ops = {
            key.removeprefix("ops_"): value
            for key, value in config.to_dict().items()
            if key.startswith("ops_")
        }
        model_args.ops = {**getattr(model_args, "ops", {}), **ops}
        if ops:
            from fsdp_turbo.ops import set_ops_backend_config

            set_ops_backend_config(ops)

        turbo_model = build_deepseek_v4_model(model_args=model_args, tokenizer=tokenizer)
        model = cls(turbo_model.model, model_args)
        model.tokenizer = tokenizer
        configured_dtype = getattr(config, "dtype", None)
        if isinstance(configured_dtype, str):
            configured_dtype = configured_dtype.strip().lower()
        parameter_dtype = get_dtype(
            "fp32" if configured_dtype == "auto" else configured_dtype or "bf16"
        )
        prepare_deepseek_v4_model_for_fsdp(
            model,
            device=torch.accelerator.current_accelerator(),
            parameter_dtype=parameter_dtype,
            move_to_device=materialize,
        )
        return model

    def configure_gradient_accumulation(self, steps: int) -> None:
        """Scale Turbo auxiliary gradients with Training's accumulated main loss."""
        self._loss_backward_scale = 1.0 / steps

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        use_cache: bool = False,
        **kwargs: torch.Tensor,
    ) -> MoeCausalLMOutputWithPast:
        """Preserve Turbo raw loss and inject auxiliary gradients exactly once."""
        if use_cache:
            raise ValueError("DeepSeek-V4 Training requires use_cache=False.")
        if kwargs:
            raise ValueError(f"Unsupported DeepSeek-V4 inputs: {sorted(kwargs)}")
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels,
            position_ids=position_ids, use_cache=False,
            loss_backward_scale=getattr(self, "_loss_backward_scale", 1.0),
        )
        # Turbo already injects MTP gradients; Training must not add its loss again.
        outputs.mtp_loss = None
        return outputs

    def init_weights(self) -> None:
        """Trainer calls this after materializing FSDP shards, as in the V4.1 lifecycle."""
        materialize_deepseek_v4_model(self)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, *, config=None, **kwargs):
        """Accept both ModelHub's custom and HF-config builder call signatures."""
        arguments = config if config is not None else pretrained_model_name_or_path
        return cls._build(arguments, materialize=True)

    @classmethod
    def _from_config(cls, config: ModelArguments) -> "DeepseekV4ForConditionalGeneration":
        """Build on meta; Trainer initializes parameters after FSDP sharding."""
        return cls._build(config, materialize=False)


__all__ = ["DeepseekV4ForConditionalGeneration"]
