"""DeepSeek-V4.1 multimodal collator backed by FSDPTurbo."""

from fsdp_training.data.datasets.lf.data_collator import _register_data_collator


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

        self.data_collator = _MultimodalCollator(
            processor,
            image_column or "images",
            max_seq_length=max_seq_length,
        )
        self.ignore_pad_token_for_loss = ignore_pad_token_for_loss
        self.pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)

    def __call__(self, features):
        from fsdp_turbo.training.dataloader import _render_multimodal_record

        image_column = self.data_collator.image_column
        # Keep Turbo's image-marker/template semantics while letting the
        # shared dataset factory operate independently of the model.
        features = [
            feature if "text" in feature else _render_multimodal_record(
                feature["messages"], feature.get(image_column), self.data_collator.processor, image_column
            )
            for feature in features
        ]
        batch = self.data_collator(features)
        if not self.ignore_pad_token_for_loss and self.pad_token_id is not None:
            padding_positions = (batch["input_ids"] == self.pad_token_id) & (batch["attention_mask"] == 0)
            batch["labels"][padding_positions] = self.pad_token_id
        return batch


_register_data_collator(
    "deepseek_v41",
    DataCollatorForDeepSeekV41,
)
