import json
from pathlib import Path

import pytest

from evals.dataset import Task, dataset_fingerprint, load_language, load_tasks


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Provide a dataset of one document and two tasks, one of them with a group."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "stars.txt").write_text("stars shine at night")
    tasks = [
        {"id": 1, "question": "what shines", "expected": "stars.txt", "answer": "stars"},
        {"id": "sl-1", "question": "kaj sveti", "expected": "stars.txt", "group": "sl-en"},
    ]
    (tmp_path / "tasks.json").write_text(json.dumps(tasks))
    return tmp_path


def test_load_tasks_reads_the_questions_in_file_order(dataset: Path) -> None:
    assert load_tasks(dataset) == [
        Task(id=1, question="what shines", expected="stars.txt"),
        Task(id="sl-1", question="kaj sveti", expected="stars.txt", group="sl-en"),
    ]


def test_dataset_fingerprint_changes_when_a_document_changes(dataset: Path) -> None:
    before = dataset_fingerprint(dataset)

    (dataset / "data" / "stars.txt").write_text("stars shine at night and at dawn")

    assert dataset_fingerprint(dataset) != before


def test_dataset_fingerprint_changes_when_a_task_changes(dataset: Path) -> None:
    before = dataset_fingerprint(dataset)

    (dataset / "tasks.json").write_text("[]")

    assert dataset_fingerprint(dataset) != before


def test_load_language_reads_dataset_json(dataset: Path) -> None:
    (dataset / "dataset.json").write_text(json.dumps({"language": "sl"}))

    assert load_language(dataset) == "sl"


def test_load_language_without_dataset_json(dataset: Path) -> None:
    assert load_language(dataset) is None
