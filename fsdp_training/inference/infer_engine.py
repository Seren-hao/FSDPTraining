import time
from typing import Callable

import torch
import torch.distributed as dist
from tqdm import tqdm

from fsdp_training.log import print_rank


class InferEngine:
    """Execute distributed preprocessing, generation, and decoding."""

    def __init__(self, args, adapter, inference_dataloader, total_samples: int):
        self.args = args
        self.adapter = adapter
        self.inference_dataloader = inference_dataloader
        self.total_samples = total_samples

    def infer(self, sample_builder: Callable[[dict, int], list[dict]]) -> list[tuple[dict, dict]]:
        inference_results = []
        global_rank = dist.get_rank()
        world_size = dist.get_world_size()
        progress = tqdm(total=self.total_samples, desc="Inference", unit="sample",
                        disable=global_rank != 0)
        total_started = time.perf_counter()

        for step_index, item in enumerate(self.inference_dataloader):
            global_index = step_index * world_size + global_rank
            is_padding = global_index >= self.total_samples
            global_index = 0 if is_padding else global_index
            inputs = self.adapter.preprocess(sample_builder(item, global_index))
            input_token_count = int(inputs["input_ids"].shape[-1])
            with torch.inference_mode():
                started = time.perf_counter()
                outputs = self.adapter.generate(inputs, self.args.inference.generation)
                duration = time.perf_counter() - started
            result = None if is_padding else (
                item,
                {
                    "input_token_count": input_token_count,
                    "output_token_count": max(0, int(outputs.shape[-1]) - input_token_count),
                    "inference_duration": duration,
                    "output_text": self.adapter.decode(inputs, outputs),
                    "global_index": global_index,
                },
            )
            batch_results = self.gather_batch_results(result)
            inference_results.extend(batch_results)
            progress.update(len(batch_results))
            for batch_item, batch_result in batch_results:
                self._log_result(batch_item, batch_result)

        progress.close()
        total_duration = time.perf_counter() - total_started
        total_output_tokens = sum(result["output_token_count"] for _, result in inference_results)
        print_rank(print, "===== Inference Summary =====")
        print_rank(print, f"Total processed samples: {len(inference_results)}")
        print_rank(print, f"Total inference duration: {total_duration:.4f} seconds")
        speed = total_output_tokens / total_duration if total_duration else 0.0
        print_rank(print, f"Overall inference speed: {speed:.2f} tokens/second")
        return inference_results

    @staticmethod
    def gather_batch_results(result: tuple[dict, dict] | None) -> list[tuple[dict, dict]]:
        gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(result, gathered, dst=0)
        if dist.get_rank() != 0:
            return []
        return sorted((item for item in gathered if item is not None),
                      key=lambda pair: pair[1]["global_index"])

    @staticmethod
    def _log_result(item: dict, result: dict) -> None:
        print_rank(print, f"----- Sample {result['global_index'] + 1} -----")
        print_rank(print, f"Prompt: {item.get('text', item.get('messages'))}")
        print_rank(print, f"Inference result: {result['output_text']}")
