from .vqa2_dataset import VQA2ValDataset


eval_dataset_dict = {
    "vqa2_val": VQA2ValDataset,
}


def get_eval_dataset(dataset_type: str):
    """Return the dataset builder registered for ``dataset_type``."""
    try:
        return eval_dataset_dict[dataset_type]
    except KeyError:
        supported = ", ".join(sorted(eval_dataset_dict)) or "<none>"
        raise ValueError(
            f"Unsupported evaluation dataset_type {dataset_type!r}. "
            f"Registered evaluation datasets: {supported}."
        ) from None
