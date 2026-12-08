from dataclasses import field
from typing import Any, Dict, List, Literal, Optional

from fsdp_training.config.arguments.base_args import BaseArguments
from fsdp_training.params.feature_args import FeatureArguments
from fsdp_training.params.model_args import ModelArguments
from fsdp_training.params.parallel_args import ParallelArguments, validate_host_vocab_load_broadcast
from fsdp_training.params.training_args import TrainingArguments


class GenerationArguments(BaseArguments):
    max_new_tokens: int = 512
    do_sample: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: float = 1.0
    use_cache: bool = True

    def to_generate_kwargs(self, distributed: bool = False) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "repetition_penalty": self.repetition_penalty,
            "use_cache": self.use_cache,
        }
        if distributed:
            kwargs["synced_gpus"] = True
        if self.do_sample:
            for key in ("temperature", "top_p", "top_k"):
                value = getattr(self, key)
                if value is not None:
                    kwargs[key] = value
        return kwargs


class InferenceRuntimeArguments(BaseArguments):
    load: Optional[str] = None
    load_format: Literal["auto", "hf", "dcp"] = "hf"
    load_strict: bool = True
    load_rank0_and_broadcast: bool = False
    seed: int = 42
    use_deter_comp: bool = False
    init_model_with_meta_device: bool = True
    plugin: List[str] = field(default_factory=list)
    adapter: str = "qwen3_5"
    processor_path: Optional[str] = None
    enable_thinking: bool = False
    generation: GenerationArguments = field(default_factory=GenerationArguments)
    data_path: Optional[str] = None
    output_path: Optional[str] = None

    def apply_to_training(self, training_args: TrainingArguments) -> None:
        training_args.seed = self.seed
        training_args.use_deter_comp = self.use_deter_comp
        training_args.init_model_with_meta_device = self.init_model_with_meta_device
        training_args.plugin = list(self.plugin)
        training_args.load_strict = self.load_strict
        training_args.load_rank0_and_broadcast = self.load_rank0_and_broadcast


class InferenceArguments(BaseArguments):
    parallel: ParallelArguments = field(default_factory=ParallelArguments)
    model: ModelArguments = field(default_factory=ModelArguments)
    training: TrainingArguments = field(default_factory=TrainingArguments)
    features: FeatureArguments = field(default_factory=FeatureArguments)
    inference: InferenceRuntimeArguments = field(default_factory=InferenceRuntimeArguments)

    def model_post_init(self, __context):
        validate_host_vocab_load_broadcast(
            self.parallel.vp_plan,
            load_rank0_and_broadcast=self.inference.load_rank0_and_broadcast,
            section="inference",
        )
        self.inference.apply_to_training(self.training)
        self.training.compute_distributed_training(self.parallel)
