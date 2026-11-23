"""Import checks for the task entry points under ``fsdp_training.tasks``."""


def test_inference_runner_import_path():
    from fsdp_training.tasks.inference.inference_runner import InferenceRunner

    assert InferenceRunner.__module__ == "fsdp_training.tasks.inference.inference_runner"


def test_evaluation_runner_import_path():
    from fsdp_training.tasks.evaluation.evaluation_runner import EvaluationRunner

    assert EvaluationRunner.__module__ == "fsdp_training.tasks.evaluation.evaluation_runner"
