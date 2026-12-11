# Copyright 2026 Huawei Technologies Co., Ltd.
#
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

"""Register Step5 and translate Training options to Turbo model configuration."""

from __future__ import annotations

import torch
from transformers import AutoTokenizer, PretrainedConfig

from fsdp_turbo.models.step.step5 import (
    Step5ForConditionalGeneration as TurboStep5ForConditionalGeneration,
    Step5Processor,
    Step5VLConfig,
    convert_step5_model_dtype,
    register_step5,
    reject_retired_step5_options,
)
from fsdp_training.models.step5.parallel import shard_step5, set_step5_forward_prefetch
from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.params.parallel_args import EPPlanConfig, FSDPPlanConfig
from fsdp_training.utils.register import model_register

register_step5()


@model_register.register("step5")
class Step5ForConditionalGeneration(TurboStep5ForConditionalGeneration):
    """Connect the released Step5 multimodal model to Training."""

    @classmethod
    def _from_config(cls, config: Step5VLConfig, **kwargs: object) -> Step5ForConditionalGeneration:
        """Build the training model before the shared checkpointer loads its weights."""
        model = super()._from_config(config, fused_experts=True, **kwargs)
        convert_step5_model_dtype(model, torch.bfloat16)
        model.tokenizer = AutoTokenizer.from_pretrained(
            config.name_or_path, trust_remote_code=False, fix_mistral_regex=True,
        )
        if model.tokenizer.pad_token_id is None:
            model.tokenizer.pad_token = model.tokenizer.eos_token
        model.processor = Step5Processor(model.tokenizer, config)
        return model

    @classmethod
    def from_pretrained(cls, *args: object, **kwargs: object) -> Step5ForConditionalGeneration:
        """Load weights after the shared Trainer constructs and shards the model on meta."""
        raise ValueError("Step5 Training requires training.init_model_with_meta_device=true")

    def fully_shard(self, fsdp_plan: FSDPPlanConfig) -> bool:
        """Use Training's FSDP mesh after its shared expert wrapping."""
        shard_step5(self, fsdp_plan)
        return True

    def set_modules_to_prefetch(self, fsdp_plan: FSDPPlanConfig, ep_plan: EPPlanConfig | None = None) -> bool:
        """Coordinate forward prefetch across dense and already wrapped expert units."""
        set_step5_forward_prefetch(self, fsdp_plan, ep_plan)
        return True

    @staticmethod
    def _distributed_clip_grad_norm(model: torch.nn.Module, max_norm: float, norm_type: float) -> float:
        from fsdp_turbo.training.clip_grads import clip_grad_norm, compute_grad_norm

        if max_norm == float("inf"):
            return compute_grad_norm(list(model.parameters()), norm_type=norm_type)
        return clip_grad_norm(model, max_norm=max_norm, norm_type=norm_type)

    @staticmethod
    def overwrite_transformer_config(
        transformer_config: PretrainedConfig,
        model_args: ModelArguments,
        feature_args: FeatureArguments,
    ) -> Step5VLConfig:
        """Copy architecture and configure explicitly selected training kernels."""
        if not isinstance(transformer_config, Step5VLConfig):
            raise ValueError("Step5 requires a released multimodal HF config with model_type=step5_vl")
        if model_args.dtype not in (None, ""):
            raise ValueError("Set model.dtype to null so Step5 can keep its BF16 and FP32 parameter dtypes")
        if feature_args.loss_cfg.loss_type not in ("raw", "default"):
            raise ValueError("Step5 supports raw/default causal loss while retaining internal auxiliary loss")
        if feature_args.enable_chunk_loss:
            raise ValueError("Step5 uses an ordinary LM head; disable chunk loss")
        if feature_args.enable_quantization:
            quantization = feature_args.quantization_plan
            if quantization.quant_recipe != "mxfp8" or set(quantization.converters or ()) != {"quantize.moe.mx"}:
                raise ValueError("Step5 MXFP8 requires quantize.moe.mx only; keep Linear in BF16")
            if quantization.enable_fsdp_low_precision_all_gather:
                raise ValueError("Step5 MXFP8 requires enable_fsdp_low_precision_all_gather=false")
        extra = model_args.model_extra or {}
        reject_retired_step5_options(extra, section="model")
        init_attention = model_args.attn_implementation if "attn_implementation" in model_args.model_fields_set else "eager"
        if init_attention not in (None, "eager", "sdpa"):
            raise ValueError("Step5 model.attn_implementation supports eager, sdpa, or null during HF initialization")
        op_backends = {name.removeprefix("ops_"): value for name, value in extra.items() if name.startswith("ops_")}
        config = transformer_config.with_runtime_overrides(extra, op_backends)
        config._attn_implementation = init_attention
        config.name_or_path = model_args.model_name_or_path
        config._step5_training_mxfp8 = feature_args.enable_quantization
        return config
