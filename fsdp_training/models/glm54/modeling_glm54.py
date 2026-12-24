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
"""Register the FSDPTurbo GLM54 multimodal model for FSDPTraining."""

import math
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from fsdp_turbo.distributed.context_parallel.kv_allgather.tnd import (
    install_tnd_context_parallel,
    shifted_targets,
)
from fsdp_turbo.distributed.context_parallel.loss import cp_chunk_lm_loss
from fsdp_turbo.memory.chunk_loss.chunk_loss import calculate_lm_loss, chunk_loss
from fsdp_turbo.models.glm.glm54 import Glm54ForConditionalGeneration, split_glm54_tnd_batch
from fsdp_turbo.models.glm.glm54.modeling_glm54 import Glm54CausalLMOutputWithPast
from transformers import AutoConfig
from transformers.models.glm_loop.configuration_glm_loop import GlmLoopConfig

from fsdp_training.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from fsdp_training.utils.register import model_register


def _split_glm54_packed_tnd(module, args, kwargs):
    """Forward pre-hook: prepare packed-TND plan, per-doc 3D MRoPE, and CP slice."""
    split = split_glm54_tnd_batch(module, kwargs)
    return args, (kwargs if split is None else split)


@model_register.register("glm54")
class Glm54TrainingModel(Glm54ForConditionalGeneration):
    """Inherit Turbo computation and the native unshifted-label loss contract.

    The Turbo expert forward bypasses transformers' experts dispatch (its own grouped_matmul keeps
    the HF sort/reduction); the marker below satisfies transformers' ``_can_set_experts_implementation``
    source heuristic so the config default stays "grouped_mm" instead of being silently downgraded
    to "eager" (which would skip the Turbo grouped_matmul path entirely).
    """

    # @use_experts_implementation (marker only; see docstring)
    def __init__(self, config: GlmLoopConfig, indexer_backward_scale: float = 1.0) -> None:
        super().__init__(config, indexer_backward_scale=indexer_backward_scale)
        self._tnd_pre_hook_registered = False
        if getattr(config.text_config, "_neat_packing", False) and is_parallel_state_initialized():
            ps = get_parallel_state()
            self._install_glm54_tnd(ps.get_kvallgather_group())

    def _install_glm54_tnd(self, cp_group) -> None:
        if getattr(self, "tnd_context_parallel", None) is not None:
            return
        style = getattr(self.config.text_config, "_tnd_exchange_style", "full_prefix")
        install_tnd_context_parallel(self, cp_group, SimpleNamespace(tnd_exchange_style=style))
        if not getattr(self, "_tnd_pre_hook_registered", False):
            self.register_forward_pre_hook(_split_glm54_packed_tnd, with_kwargs=True)
            self._tnd_pre_hook_registered = True

    def configure_context_parallel(self, cp_group, ulysses_group=None) -> None:
        """Install packed-TND KV-AllGather CP when requested via ParallelApplier."""
        if ulysses_group is not None and dist.is_initialized() and dist.get_world_size(ulysses_group) > 1:
            raise NotImplementedError(
                "GLM54 packed-TND CP uses kvallgather_parallel_size; set ulysses_parallel_size=1."
            )
        self._install_glm54_tnd(cp_group)

    @staticmethod
    def overwrite_transformer_config(config, model_args, feature_args):
        """Forward TND packing options, chunk loss size, and indexer loss coefficient."""
        coefficient = getattr(model_args, "indexer_loss_coeff", 0.0)
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("model.indexer_loss_coeff must be finite and non-negative.")
        config.text_config.indexer_loss_coeff = float(coefficient)
        chunkloss_plan = getattr(feature_args, "chunkloss_plan", None)
        config.text_config._chunk_loss_size = (
            getattr(chunkloss_plan, "chunk_size", 1024) if chunkloss_plan is not None else 1024
        )
        config.text_config._neat_packing = bool(getattr(model_args, "neat_packing", False))
        config.text_config._tnd_exchange_style = str(getattr(model_args, "tnd_exchange_style", "full_prefix"))
        return config

    def configure_gradient_accumulation(self, steps: int) -> None:
        """Normalize the attached Indexer KL gradient with the trainer's accumulation factor."""
        for layer in self.model.language_model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None and hasattr(layer, "_checkpoint_wrapped_module"):
                attn = getattr(layer._checkpoint_wrapped_module, "self_attn", None)
            if attn is not None:
                attn.indexer_backward_scale = 1.0 / steps

    def forward(self, *args: object, **kwargs: object) -> Glm54CausalLMOutputWithPast:
        """Run GLM54 forward with lazy packed-TND installation and ChunkLoss wiring."""
        if getattr(self, "tnd_context_parallel", None) is None and (
            kwargs.get("cu_seqlens") is not None or kwargs.get("sfa_layout") == "TND"
        ):
            if not is_parallel_state_initialized():
                raise RuntimeError("GLM54 packed-TND requires initialized parallel_state.")
            self._install_glm54_tnd(get_parallel_state().get_kvallgather_group())
            split = split_glm54_tnd_batch(self, kwargs)
            if split is not None:
                kwargs = split
        if getattr(self, "enable_chunk_loss", False) and kwargs.get("labels") is not None and kwargs.get("loss_ctx") is None:
            labels = kwargs["labels"]
            chunk_size = int(getattr(self.config.text_config, "_chunk_loss_size", 1024))
            runtime = getattr(self, "tnd_context_parallel", None)
            if runtime is not None and runtime.plan is not None:
                plan = runtime.plan
                local_shift_labels = shifted_targets(labels, list(plan.cu_ends), list(plan.cuts), plan.rank)

                def loss_context(hidden, weight, bias, _labels=None):
                    return cp_chunk_lm_loss(
                        hidden,
                        labels,
                        weight,
                        runtime.group,
                        chunk_size=chunk_size,
                        chunk_loss_fn=lambda h, w, loss_chunks, cs: chunk_loss(
                            h, w, bias, calculate_lm_loss, loss_chunks, cs
                        ),
                        local_shift_labels=local_shift_labels,
                    )

                kwargs["loss_ctx"] = loss_context
            else:
                attn_mask = kwargs.get("attention_mask")
                if isinstance(attn_mask, torch.Tensor) and attn_mask.ndim == 2:
                    labels = labels.masked_fill(~attn_mask.to(device=labels.device, dtype=torch.bool), -100)
                shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
                normalizer = shift_labels.ne(-100).sum().clamp_min(1)
                chunks = [
                    {"shift_labels": part, "alpha": normalizer, "reduction": "sum"}
                    for part in shift_labels.split(chunk_size, dim=1)
                ]

                def loss_context(hidden, weight, bias, _labels=None):
                    return chunk_loss(hidden, weight, bias, calculate_lm_loss, chunks, chunk_size)

                kwargs["loss_ctx"] = loss_context
        return super().forward(*args, **kwargs)


AutoConfig.register("glm_loop", GlmLoopConfig, exist_ok=True)
