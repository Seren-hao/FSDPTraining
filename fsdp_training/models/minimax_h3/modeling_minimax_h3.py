"""Register the Turbo H3 training model and map Training configuration."""

import json
from pathlib import Path

import torch.distributed as dist

from fsdp_turbo.models.minimax.minimax_h3 import MiniMaxH3ForTraining as TurboMiniMaxH3ForTraining
from fsdp_training.checkpoint.convert import WEIGHT_TRANSFORM_PIPELINES
from fsdp_training.checkpoint.minimax_h3_bf16_rounding import MiniMaxH3BF16WeightRounding
from fsdp_training.distributed.parallel_state import get_parallel_state
from fsdp_training.models.base_model import BaseModel, WeightInitMixin
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.utils.register import model_register


# Set to True to round initial HF weights through BF16 for numerical comparisons.
ALIGN_BF16_ROUND = False

if ALIGN_BF16_ROUND:
    WEIGHT_TRANSFORM_PIPELINES["minimax_h3"] = MiniMaxH3BF16WeightRounding


@model_register.register("minimax_h3")
class MiniMaxH3ForTraining(WeightInitMixin, TurboMiniMaxH3ForTraining, BaseModel):
    """Keep Training construction while inheriting all Turbo computation."""

    @classmethod
    def _from_config(cls, config: ModelArguments) -> "MiniMaxH3ForTraining":
        """Read the structure config and pass explicit deterministic replay context."""
        model_config = json.loads((Path(config.model_name_or_path) / "config.json").read_text())
        if getattr(config, "dit_num_layers", None) is not None:
            model_config["num_layers"] = int(config.dit_num_layers)
        state = get_parallel_state() if dist.is_initialized() else None
        return cls(
            **model_config,
            attn_implementation=config.attn_implementation,
            loss_replay_seed=getattr(config, "loss_replay_seed", None),
            loss_replay_data_parallel_rank=state.get_dp_rank() if state else 0,
            loss_replay_data_parallel_size=state.get_dp_group_size() if state else 1,
        )

    @classmethod
    def from_pretrained(cls, config: ModelArguments) -> "MiniMaxH3ForTraining":
        """Construct the model; Training's HF checkpointer loads the weights."""
        return cls._from_config(config)
