# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Optional training hooks that connect the Turbo model to FSDPTraining."""

from __future__ import annotations

from functools import partial

from fsdp_turbo.models.deepseek.deepseek_v41.lm_head import ChunkedLMHead


def _apply_chunkloss(features, model):
    """Use Turbo's head interface instead of the generic Linear forward wrapper."""
    if not features.enable_chunk_loss:
        return
    head = model.model.head
    if isinstance(head, ChunkedLMHead):
        head.chunk_loss_size = features.chunkloss_plan.chunk_size
    else:
        model.model.head = ChunkedLMHead(head, chunk_loss_size=features.chunkloss_plan.chunk_size)
    model.chunk_loss = True


def configure_training_hooks(model):
    """Attach optional provider hooks consumed by the shared generic Trainer."""
    model._fsdp_training_apply_chunkloss = partial(_apply_chunkloss, model=model)
    return model
