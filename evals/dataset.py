import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

TASKS_FILE = "tasks.json"
"""The file of a dataset that holds the questions."""
DATA_DIRECTORY = "data"
"""The folder of a dataset that holds the documents to index."""
DATASET_FILE = "dataset.json"
"""The optional file of a dataset that describes it, such as {"language": "en"}."""


@dataclass(frozen=True)
class Task:
    """Hold one question and the name of the document file that answers it.

    Attributes:
        id: The ID of the task in its dataset.
        question: The question to search for.
        expected: The file that answers the question, or a list of files when the answer needs several. The task counts
            as found at the rank of the best-ranked of them.
        group: An optional label such as sl-en, so that the result also totals each kind of task on its own.
    """

    id: int | str
    question: str
    expected: str | list[str]
    group: str | None = None


def load_tasks(dataset_directory: Path) -> list[Task]:
    """Read the tasks file of a dataset.

    Args:
        dataset_directory: The dataset folder.

    Returns:
        The tasks in file order.
    """
    entries = json.loads((dataset_directory / TASKS_FILE).read_text())
    return [
        Task(id=entry["id"], question=entry["question"], expected=entry["expected"], group=entry.get("group"))
        for entry in entries
    ]


def load_language(dataset_directory: Path) -> str | None:
    """Read the language of the documents and questions of a dataset from its dataset.json.

    Args:
        dataset_directory: The dataset folder.

    Returns:
        The language, such as en, or None when the dataset has no dataset.json or it names no language.
    """
    path = dataset_directory / DATASET_FILE
    if not path.is_file():
        return None

    return json.loads(path.read_text()).get("language")


def dataset_fingerprint(dataset_directory: Path) -> str:
    """Hash the tasks and the documents of a dataset, so that two runs show whether they used the same data.

    Args:
        dataset_directory: The dataset folder.

    Returns:
        The SHA-256 hex digest over tasks.json and the name and bytes of each document, in sorted order.
    """
    digest = hashlib.sha256()
    files = [dataset_directory / TASKS_FILE, *sorted((dataset_directory / DATA_DIRECTORY).iterdir())]
    for path in files:
        if path.is_file():
            digest.update(path.relative_to(dataset_directory).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes() + b"\0")

    return digest.hexdigest()
