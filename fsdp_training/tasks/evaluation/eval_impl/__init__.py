from .impl_vqa2val import VQA2Evaluator


eval_impl_dict = {
    "vqa2_val": VQA2Evaluator,
}


def get_eval_impl(dataset_type: str):
    """Return the evaluator registered for ``dataset_type``."""
    try:
        return eval_impl_dict[dataset_type]
    except KeyError:
        supported = ", ".join(sorted(eval_impl_dict)) or "<none>"
        raise ValueError(
            f"Unsupported evaluation dataset_type {dataset_type!r}. "
            f"Registered evaluators: {supported}."
        ) from None
