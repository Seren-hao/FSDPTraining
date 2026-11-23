"""CPU unit tests for the migrated VQA v2.0 evaluation framework."""

import json

import pytest

from fsdp_training.tasks.evaluation.eval_datasets import VQA2ValDataset, get_eval_dataset
from fsdp_training.tasks.evaluation.eval_datasets.vqa2_dataset import VQA
from fsdp_training.tasks.evaluation.eval_impl import VQA2Evaluator, get_eval_impl
from fsdp_training.tasks.evaluation.string_utils import process_answer


QUESTIONS = {
    "questions": [
        {"question_id": 1, "image_id": 10, "question": "What color is the bus?"},
        {"question_id": 2, "image_id": 10, "question": "Is the bus full?"},
        {"question_id": 3, "image_id": 20, "question": "How many wheels are visible?"},
    ]
}


def _annotation(question_id, image_id, answers, answer_type, question_type):
    return {
        "question_id": question_id,
        "image_id": image_id,
        "question_type": question_type,
        "answer_type": answer_type,
        "multiple_choice_answer": answers[0],
        "answers": [{"answer": answer, "answer_type": answer_type} for answer in answers],
    }


ANNOTATIONS = {
    "annotations": [
        _annotation(1, 10, ["red"] * 10, "other", "what"),
        _annotation(2, 10, ["yes"] * 10, "yes/no", "is the"),
        _annotation(3, 20, ["four"] * 8 + ["2"] * 2, "number", "how many"),
    ]
}


@pytest.fixture
def vqa_root(tmp_path):
    (tmp_path / VQA2ValDataset.QUESTIONS_FILE).write_text(json.dumps(QUESTIONS), encoding="utf-8")
    (tmp_path / VQA2ValDataset.ANNOTATIONS_FILE).write_text(json.dumps(ANNOTATIONS), encoding="utf-8")
    (tmp_path / VQA2ValDataset.IMAGES_DIR).mkdir()
    return tmp_path


def test_vqa_index_and_filters(vqa_root):
    vqa = VQA(
        annotation_file=vqa_root / VQA2ValDataset.ANNOTATIONS_FILE,
        question_file=vqa_root / VQA2ValDataset.QUESTIONS_FILE,
    )
    assert vqa.getQuesIds() == [1, 2, 3]
    assert vqa.getQuesIds(imgIds=20) == [3]
    assert vqa.getQuesIds(quesTypes=["what", "is the"]) == [1, 2]
    assert vqa.getQuesIds(ansTypes="yes/no") == [2]
    assert set(vqa.imgToQA) == {10, 20}
    assert len(vqa.qa) == len(vqa.qqa) == 3


def test_vqa_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        VQA(annotation_file=tmp_path / "missing.json", question_file=tmp_path / "missing2.json")


def test_dataset_missing_images_dir(vqa_root):
    (vqa_root / VQA2ValDataset.IMAGES_DIR).rmdir()
    with pytest.raises(FileNotFoundError, match="VQA image directory does not exist"):
        VQA2ValDataset(vqa_root)


def test_evaluation_registry_validation():
    assert get_eval_dataset("vqa2_val") is VQA2ValDataset
    assert get_eval_impl("vqa2_val") is VQA2Evaluator
    with pytest.raises(ValueError, match="Unsupported evaluation dataset_type 'unknown'"):
        get_eval_dataset("unknown")
    with pytest.raises(ValueError, match="Unsupported evaluation dataset_type 'unknown'"):
        get_eval_impl("unknown")


def test_dataset_sample_fields(vqa_root):
    dataset = VQA2ValDataset(vqa_root)
    assert len(dataset) == 3
    item = dataset[0]
    assert item["question_id"] == 1
    assert item["image"] == str(vqa_root / "val2014" / "COCO_val2014_000000000010.jpg")
    assert item["text"] == f"What color is the bus?\n{VQA2ValDataset.PROMPT_SUFFIX}"
    assert item["answers"] == ["red"] * 10
    assert item["multiple_choice_answer"] == "red"
    assert item["answer_type"] == "other"
    assert item["question_type"] == "what"
    assert [sample["question_id"] for sample in dataset] == [1, 2, 3]


def test_dataset_max_samples(vqa_root):
    assert len(VQA2ValDataset(vqa_root, max_samples=2)) == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("The Left.", "left"),
        ("a dog", "dog"),
        ("isnt", "isn't"),
        ("two", "2"),
        ("red", "red"),
    ],
)
def test_process_answer(raw, expected):
    assert process_answer(raw) == expected


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("red", 1.0),
        ("Red.", 1.0),
        ("blue", 0.0),
    ],
)
def test_score_answer_unanimous(prediction, expected):
    score = VQA2Evaluator._score_answer(prediction, ["red"] * 10)
    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        # Official VQA v2.0 soft accuracy: for each of the 10 annotator answers,
        # count how many of the other 9 match the prediction and take
        # min(count / 3, 1); average over the 10 positions.
        ("four", 1.0),   # every position sees 7 or 8 matching golds, capped at 1
        ("2", 0.6),      # 8 positions see 2 matching golds (2/3), 2 positions see 1 (1/3)
        ("right", 0.0),  # no annotator agreed
    ],
)
def test_score_answer_partial(prediction, expected):
    score = VQA2Evaluator._score_answer(prediction, ["four"] * 8 + ["2"] * 2)
    assert score == pytest.approx(expected)


def test_evaluator_update_and_finalize(vqa_root, tmp_path):
    dataset = VQA2ValDataset(vqa_root)
    evaluator = VQA2Evaluator(
        result_output_path=str(tmp_path / "outputs"),
        model_name="toy",
        dataset_name="vqa2_val",
    )
    evaluator.update(dataset[0], "red")
    evaluator.update(dataset[1], "no")
    metrics = evaluator.finalize()

    assert metrics["overall"] == 50.0
    assert metrics["answer_type"] == {"other": 100.0, "yes/no": 0.0}
    assert metrics["question_type"] == {"is the": 0.0, "what": 100.0}

    outputs = tmp_path / "outputs"
    predictions = json.loads((outputs / "toy_vqa2_val_predictions.json").read_text(encoding="utf-8"))
    saved_metrics = json.loads((outputs / "toy_vqa2_val_metrics.json").read_text(encoding="utf-8"))
    assert predictions == [
        {"question_id": 1, "answer": "red"},
        {"question_id": 2, "answer": "no"},
    ]
    assert saved_metrics == metrics
