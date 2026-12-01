import logging

from fsdp_training.utils.register import collator_register as DATA_COLLATOR

logger = logging.getLogger(__name__)


def resolve_data_collator(collate_param, dataset_param):
    collate_kwargs = dict(collate_param or {})
    collator_id = collate_kwargs.pop("collator_id", None)
    model_name = collate_kwargs.pop("model_name", None)

    if model_name is not None:
        logger.warning(
            "model_name is deprecated and will be removed in a future version. "
            "Please use collator_id instead. "
            f"Available collator_ids: {', '.join(sorted(DATA_COLLATOR))}."
        )

    if collator_id is not None and model_name is not None and collator_id != model_name:
        raise ValueError(
            "collator_id and deprecated model_name refer to different data collators: "
            f"{collator_id} != {model_name}."
        )

    data_collate_type = collator_id or model_name

    if data_collate_type is None:
        raise ValueError(
            "No data collator is specified. Please set "
            "data.dataloader_param.collate_param.collator_id "
            "(or deprecated model_name)."
        )

    if data_collate_type not in DATA_COLLATOR:
        raise ValueError(
            f"No data collator is registered as {data_collate_type}. "
            f"Available collators: {', '.join(sorted(DATA_COLLATOR))}."
        )
    return DATA_COLLATOR[data_collate_type], collate_kwargs
