import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

os.environ["USE_TF"] = "FALSE"

import torch
import torch.distributed as dist
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from fsdp_training.checkpoint.dcp_checkpointer import DistributedCheckpointer
from fsdp_training.checkpoint.hf_checkpointer import HuggingFaceCheckpointer
from fsdp_training.checkpoint.hf_utils import looks_like_hf_weight_dir
from fsdp_training.checkpoint.utils import retie_embeddings
from fsdp_training.config.config_manager import ConfigManager
from fsdp_training.distributed.parallel_state import init_parallel_state
from fsdp_training.distributed.torch_parallelize import ParallelApplier
from fsdp_training.tasks.inference.adapters import build_adapter
from fsdp_training.tasks.inference.infer_engine import InferEngine
from fsdp_training.tasks.inference.modality import validate_inference_modality_plan
from fsdp_training.log import init_logger, print_rank
from fsdp_training.models.modelhub import ModelHub
from fsdp_training.params.inference_args import InferenceArguments
from fsdp_training.utils.device import (
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
    set_accelerator_compatible,
)
from fsdp_training.utils.random import set_seed
from fsdp_training.utils.register import import_plugin
from fsdp_training.utils.utils import to_empty_if_needed


logger = logging.getLogger(__name__)


class InferenceRunner:
    """Build FSDP2 inference components and run JSON samples."""

    def __init__(self, args: InferenceArguments, data_provider: Optional[Callable] = None):
        self.args = args
        self.data_provider = data_provider
        self.initialize()
        self.inference_data = self.get_data()
        validate_inference_modality_plan(
            self.inference_data,
            args.parallel.fsdp_plan.apply_modules,
            dist.get_world_size(),
        )
        self.model = self.get_model()
        self.adapter = self.get_adapter()
        self.inference_dataloader = self.get_dataloader(self.inference_data)
        self.engine = InferEngine(args, self.adapter, self.inference_dataloader,
                                  len(self.inference_data))

    def initialize(self) -> None:
        args = self.args
        set_accelerator_compatible(get_torch_device())
        init_logger()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.accelerator.set_device_index(local_rank)
        self.device = torch.device(f"{get_device_type()}:{local_rank}")
        set_seed(args.training.seed, set_deterministic=args.training.use_deter_comp)
        import_plugin(getattr(args.training, "plugin", []))
        if not dist.is_initialized():
            dist.init_process_group(
                backend=get_dist_comm_backend(cpu=args.parallel.fsdp_plan.cpu_offload),
                device_id=self.device,
            )
        init_parallel_state(**args.parallel.to_dict())

    def get_model(self):
        args = self.args
        # Qwen3.5 inference is run with trust_remote_code=True (loading fails with
        # False), so it is fixed here instead of being exposed in the yaml.
        args.model.trust_remote_code = True
        model = ModelHub.build(args.model, args.features, args.training)
        model = ParallelApplier(args.parallel, args.training)(model)
        load_path = args.inference.load
        if args.training.init_model_with_meta_device:
            if not load_path:
                raise ValueError("Meta initialization requires inference.load")
            target = "cpu" if args.parallel.fsdp_plan.cpu_offload else get_device_type()
            to_empty_if_needed(model, device=target)
        retie_embeddings(model)
        if load_path:
            load_format = args.inference.load_format
            if load_format == "auto":
                load_format = "hf" if looks_like_hf_weight_dir(load_path) else "dcp"
            checkpointer = HuggingFaceCheckpointer if load_format == "hf" else DistributedCheckpointer
            checkpointer.load(
                path=load_path,
                state={"model": model},
                model_id=args.model.model_id,
                load_strict=args.inference.load_strict,
                load_rank0_and_broadcast=args.inference.load_rank0_and_broadcast,
            )
        model.eval()
        return model

    def get_adapter(self):
        args = self.args
        return build_adapter(
            args.inference.adapter,
            model=self.model,
            processor_path=args.inference.processor_path or args.model.model_name_or_path,
            device=self.device,
            param_dtype=args.parallel.fsdp_plan.param_dtype,
            enable_thinking=args.inference.enable_thinking,
        )

    @staticmethod
    def get_sample(item: dict, index: int) -> list[dict]:
        if "messages" in item:
            return item["messages"]
        if not isinstance(item.get("text"), str):
            raise ValueError(f"Inference sample {index} must contain a text string")
        messages = []
        for media_type in ("image", "video"):
            value = item.get(media_type, [])
            values = [value] if isinstance(value, str) else (value or [])
            if not isinstance(values, list) or not all(isinstance(path, str) for path in values):
                raise ValueError(f"Inference sample {index} {media_type} must be a string or list")
            messages.extend({"type": media_type, "value": path} for path in values)
        messages.append({"type": "text", "value": item["text"]})
        return messages

    def get_data(self) -> Sequence[dict]:
        if self.data_provider is not None:
            return self.data_provider(self.args)
        data_path = self.args.inference.data_path
        if not data_path or not os.path.isfile(data_path):
            raise FileNotFoundError(f"Inference data file does not exist: {data_path}")
        with open(data_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
            raise ValueError("Inference data file must contain a JSON list of objects")
        return data

    @staticmethod
    def get_dataloader(inference_data: Sequence[dict]) -> StatefulDataLoader:
        sampler = StatefulDistributedSampler(
            inference_data,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=False,
            drop_last=False,
        )
        return StatefulDataLoader(inference_data, sampler=sampler, batch_size=None, num_workers=0)

    def infer(self) -> list[tuple[dict, dict]]:
        results = self.engine.infer(sample_builder=self.get_sample)
        output_path = self.args.inference.output_path
        if dist.get_rank() == 0 and output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            serializable = [{"input": item, **result} for item, result in results]
            path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
            print_rank(print, f"Inference results saved to {path}")
        return results


if __name__ == "__main__":
    arguments = ConfigManager(config_class=InferenceArguments).load_and_parse()
    InferenceRunner(args=arguments).infer()
