"""DeepSeek-V4.1 multimodal collator backed by FSDPTurbo."""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from fsdp_training.utils.register import collator_register
from fsdp_training.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized


@collator_register.register("deepseek_v41")
class DataCollatorForDeepSeekV41:
    """Render and collate DeepSeek-V4.1 records with Turbo's processor."""

    def __init__(
        self,
        processor=None,
        image_column=None,
        max_seq_length=None,
        ignore_pad_token_for_loss=True,
        dataset_param=None,
        model=None,
        **kwargs,
    ):
        from fsdp_turbo.training.dataloader import _MultimodalCollator

        if dataset_param is not None:
            image_column = image_column or dataset_param.attr.images or "images"
            if max_seq_length is None:
                max_seq_length = getattr(dataset_param.basic_parameters, "cutoff_len", None)
        if processor is None and model is not None:
            from fsdp_turbo.models.deepseek.deepseek_v41.processor import DeepSeekV41Processor

            processor = DeepSeekV41Processor(model.tokenizer, model.model_args)
        if processor is None:
            raise ValueError("DataCollatorForDeepSeekV41 requires a processor or model.")

        self.neat_packing = dataset_param is not None and dataset_param.basic_parameters.neat_packing
        self.data_collator = _MultimodalCollator(
            processor,
            image_column or "images",
            max_seq_length=max_seq_length,
            data_cfg=(
                SimpleNamespace(max_seq_length=max_seq_length or processor.model_args.max_seq_len)
                if self.neat_packing else None
            ),
        )
        self.ignore_pad_token_for_loss = ignore_pad_token_for_loss
        self.pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)
        self.max_seq_length = max_seq_length
        self.model_args = processor.model_args
        # Capture only the CP size here; DataLoader workers must not use distributed collectives.
        self.cp_size = get_parallel_state().get_kvallgather_group_size() if is_parallel_state_initialized() else 1

    @staticmethod
    def _collate_packed_tnd(features):
        """Turn one offline packed row into an unpadded TND stream."""
        if len(features) != 1:
            raise ValueError("packed TND requires training.micro_batch_size=1.")
        feature = features[0]
        actual_seq_len = torch.as_tensor(list(feature["cu_seqlens"])[1:], dtype=torch.int32)
        return {
            "input_ids": torch.as_tensor([feature["input_ids"]], dtype=torch.long),
            "labels": torch.as_tensor([feature["labels"]], dtype=torch.long),
            "attention_mask": torch.as_tensor([feature["attention_mask"]], dtype=torch.long),
            "sfa_layout": "TND",
            "actual_seq_len": actual_seq_len,
        }

    def __call__(self, features):
        from fsdp_turbo.training.dataloader import _render_multimodal_record

        if "cu_seqlens" in features[0]:
            return self._collate_packed_tnd(features)

        image_column = self.data_collator.image_column
        # Keep Turbo's image-marker/template semantics while letting the
        # shared dataset factory operate independently of the model.
        def render(feature):
            return feature if "text" in feature else _render_multimodal_record(
                feature["messages"], feature.get(image_column), self.data_collator.processor, image_column
            )

        if self.neat_packing:
            if len(features) != 1:
                raise ValueError("DeepSeek TND requires micro_batch_size=1.")
            documents = features[0].get("documents") or [features[0]]
            features = [{"documents": [render(doc) for doc in documents], "sfa_layout": "TND"}]
        else:
            features = [render(feature) for feature in features]
        batch = self.data_collator(features)
        if self.cp_size > 1 and not self.neat_packing:
            from fsdp_turbo.models.deepseek.deepseek_v41.context_parallel import validate_sequence_length

            layout = batch.get("sfa_layout", "BSND")
            if isinstance(layout, (list, tuple)) and len(layout) == 1:
                layout = layout[0]
            if layout != "BSND" or batch.get("actual_seq_len") is not None:
                raise ValueError("DeepSeek-V4.1 CP requires unpacked BSND batches.")
            # Turbo fuses full image batches before splitting hidden states across CP ranks.
            if batch.get("images") is None or batch.get("token_types") is None:
                raise ValueError("DeepSeek-V4.1 CP requires complete Turbo processor batches with images and token_types.")
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            if attention_mask.shape != input_ids.shape or not torch.all(
                (attention_mask == 0) | (attention_mask == 1)
            ).item():
                raise ValueError("DeepSeek-V4.1 CP requires a binary attention_mask matching input_ids.")
            if torch.any(~attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()).item():
                raise ValueError("DeepSeek-V4.1 CP supports right padding only.")

            ratios = (ratio for ratio in self.model_args.compress_ratios[: self.model_args.n_layers] if ratio > 1)
            alignment = self.cp_size * math.lcm(1, *ratios)
            length = input_ids.shape[1]
            padded_length = ((length + alignment - 1) // alignment) * alignment
            if self.max_seq_length is not None and padded_length > self.max_seq_length:
                raise ValueError("DeepSeek-V4.1 CP padding exceeds data cutoff_len.")
            validate_sequence_length(padded_length, self.cp_size, self.model_args)

            padding = padded_length - length
            pad_token_id = self.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.data_collator.processor.tokenizer.eos_token_id
            batch["input_ids"] = F.pad(input_ids, (0, padding), value=pad_token_id)
            batch["attention_mask"] = F.pad(attention_mask, (0, padding), value=0)
            batch["token_types"] = F.pad(batch["token_types"], (0, padding), value=-1)
            batch["labels"] = F.pad(
                batch["labels"].masked_fill(~attention_mask.bool(), -100), (0, padding), value=-100
            )
        if not self.neat_packing and not self.ignore_pad_token_for_loss and self.pad_token_id is not None:
            padding_positions = (batch["input_ids"] == self.pad_token_id) & (batch["attention_mask"] == 0)
            batch["labels"][padding_positions] = self.pad_token_id
        return batch
