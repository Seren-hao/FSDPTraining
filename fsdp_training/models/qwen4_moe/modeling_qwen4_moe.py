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

from copy import deepcopy

from fsdp_turbo.models.qwen.qwen4_moe import Qwen4MoeForConditionalGeneration as TurboQwen4Moe
from fsdp_turbo.ops import set_ops_backend_config
from fsdp_training.utils.register import model_register


@model_register.register("qwen4_moe")
class Qwen4MoeForConditionalGeneration(TurboQwen4Moe):
    @staticmethod
    def overwrite_transformer_config(config, model_args, feature_args):
        config = deepcopy(config)
        if getattr(model_args, "attn_implementation", None) == "flash_attention_2":
            # Text QSA needs its own sparse mask and selects its backend independently.
            config._attn_implementation = {"": "eager", "text_config": "eager", "vision_config": "flash_attention_2"}
        for name, choices in (
            ("gdn_implementation", ("eager", "ascendc")),
            ("causal_conv1d_implementation", ("eager", "ascendc")),
            ("qsa_implementation", ("eager", "flash_attention_2")),
            ("rmsnorm_implementation", ("eager", "ascendc")),
            ("qhc_implementation", ("eager", "triton", "ascendc")),
            ("qhc_residual_injection", ("eager", "attention", "mlp", "both")),
        ):
            choice = getattr(model_args, name, "eager")
            if choice not in choices:
                raise ValueError(f"{name} must be one of {choices}")
            setattr(config.text_config, name, choice)
        rmsnormgated = getattr(model_args, "rmsnormgated_implementation", "eager")
        if rmsnormgated not in ("eager", "triton"):
            raise ValueError("rmsnormgated_implementation must be one of ('eager', 'triton')")
        config.text_config.rmsnormgated_implementation = rmsnormgated
        grouped = getattr(model_args, "use_grouped_expert_matmul", False)
        if not isinstance(grouped, bool):
            raise ValueError("use_grouped_expert_matmul must be a boolean")
        config.text_config.use_grouped_expert_matmul = grouped
        for name in ("use_fused_expert_swiglu", "use_fused_expert_permute"):
            choice = getattr(model_args, name, True)
            if not isinstance(choice, bool):
                raise ValueError(f"{name} must be a boolean")
            setattr(config.text_config, name, choice)
        if grouped:
            # Select the model's forward through the Transformers experts dispatcher.
            config.text_config._experts_implementation = "eager"
        if feature_args.enable_chunk_loss and feature_args.loss_cfg.loss_type == "raw":
            raise ValueError("Chunk loss requires the training loss callback; set loss_type=default")
        mode = getattr(model_args, "gdn_qk_l2norm_mode", "fused")
        if mode not in ("fused", "external"):
            raise ValueError("gdn_qk_l2norm_mode must be 'fused' or 'external'")
        ops = {}
        if mode == "external":
            if config.text_config.gdn_implementation != "ascendc":
                raise ValueError("External Q/K L2Norm requires gdn_implementation=ascendc")
            ops["chunk_gated_delta_rule"] = "ascendc"
        config.text_config.gdn_qk_l2norm_mode = mode
        for op, choices in (
            ("lightning_indexer_v2", ("eager", "ascendc")),
            ("qsa_id2mask", ("eager", "triton")),
        ):
            backend = getattr(model_args, f"{op}_implementation", None)
            if backend is not None:
                if backend not in choices:
                    raise ValueError(f"{op}_implementation must be one of {choices}")
                ops[op] = backend
        if ops:
            set_ops_backend_config(ops)
        return config
