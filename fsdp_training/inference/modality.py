"""Validate modality-aware distributed inference configurations."""

from fnmatch import fnmatchcase
from typing import Iterable, Mapping, Sequence


VISUAL_MODULE_PATHS = (
    "model.visual",
    "model.visual.blocks.0",
    "model.visual.merger",
)


def sample_uses_visual_tower(sample: Mapping) -> bool:
    """Return whether one supported inference sample invokes the vision tower."""
    if "messages" in sample:
        return any(
            isinstance(message, Mapping)
            and message.get("type") in {"image", "video"}
            and bool(message.get("value"))
            for message in sample["messages"] or ()
        )
    return bool(sample.get("image") or sample.get("video"))


def visual_tower_is_sharded(apply_modules: Iterable[str] | None) -> bool:
    """Return whether an FSDP apply pattern includes the vision tower."""
    patterns = tuple(apply_modules or ())
    for pattern in patterns:
        normalized = pattern.replace("{*}", "*")
        for module_path in VISUAL_MODULE_PATHS:
            if fnmatchcase(module_path, normalized) or module_path.startswith(normalized + "."):
                return True
    return False


def validate_inference_modality_plan(
    inference_data: Sequence[Mapping],
    apply_modules: Iterable[str] | None,
    world_size: int,
) -> None:
    """Reject a mixed visual/text workload when ranks would execute different graphs.

    Every rank consumes a different sample during distributed inference. A text-only
    rank skips the vision tower while an image/video rank enters it. If the vision
    tower is FSDP-sharded, those ranks issue different collectives and HCCL can fail.
    Replicated vision weights are safe because skipping the module only changes local
    work, not participation in a shared collective.
    """
    if world_size <= 1 or not visual_tower_is_sharded(apply_modules):
        return

    uses_visual = [sample_uses_visual_tower(sample) for sample in inference_data]
    if not uses_visual or all(uses_visual) or not any(uses_visual):
        return

    raise ValueError(
        "Distributed inference received both text-only and image/video samples while "
        "the vision tower is sharded by FSDP. Text-only ranks would skip vision-tower "
        "collectives and cause HCCL collective-order/size mismatch. Remove "
        "'model.visual' and 'model.visual.blocks.{*}' from "
        "parallel.fsdp_plan.apply_modules for inference, or use homogeneous "
        "text-only/visual-only inputs."
    )
