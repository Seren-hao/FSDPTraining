import pytest

from fsdp_training.tasks.inference.modality import (
    sample_uses_visual_tower,
    validate_inference_modality_plan,
    visual_tower_is_sharded,
)


TEXT_ONLY = {"text": "hello"}
WITH_IMAGE = {"image": "/tmp/example.jpg", "text": "describe"}
WITH_MESSAGES = {
    "messages": [
        {"type": "image", "value": "/tmp/example.jpg"},
        {"type": "text", "value": "describe"},
    ]
}


@pytest.mark.parametrize(
    "module_path",
    [
        "model.visual",
        "model.visual.blocks.{*}",
        "model.visual.*",
        "model.*",
        "model",
    ],
)
def test_visual_tower_sharding_patterns_are_detected(module_path):
    assert visual_tower_is_sharded([module_path])


def test_language_only_sharding_is_safe():
    modules = ["model.language_model", "model.language_model.layers.{*}", "lm_head"]
    validate_inference_modality_plan([TEXT_ONLY, WITH_IMAGE], modules, world_size=4)


def test_mixed_text_and_visual_input_rejects_sharded_vision_tower():
    with pytest.raises(ValueError, match="both text-only and image/video"):
        validate_inference_modality_plan(
            [TEXT_ONLY, WITH_IMAGE],
            ["model.visual", "model.language_model"],
            world_size=4,
        )


@pytest.mark.parametrize("samples", [[TEXT_ONLY, TEXT_ONLY], [WITH_IMAGE, WITH_MESSAGES]])
def test_homogeneous_input_modality_is_allowed(samples):
    validate_inference_modality_plan(samples, ["model.visual"], world_size=4)


def test_single_rank_is_allowed():
    validate_inference_modality_plan([TEXT_ONLY, WITH_IMAGE], ["model.visual"], world_size=1)


def test_messages_input_detects_visual_tower():
    assert not sample_uses_visual_tower(
        {"messages": [{"type": "text", "value": "hello"}]}
    )
    assert sample_uses_visual_tower(WITH_MESSAGES)
