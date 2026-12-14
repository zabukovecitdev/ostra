import hashlib
import json
from pathlib import Path

import pytest

from evals import download
from evals.dataset import dataset_fingerprint, load_language, load_tasks
from evals.download import MULTIHOP_RAG_URL, ensure_dataset, main

ARTICLES = [
    {
        "title": "Rivers &#039;rise&#039; again",
        "source": "The Verge",
        "published_at": "2023-10-01T10:00:00+00:00",
        "url": "https://example.com/rivers",
        "body": "Rivers rose across the valley.",
        "author": "A",
        "category": "science",
    },
    {
        "title": "Stars shine",
        "source": "TechCrunch",
        "published_at": "2023-10-02T10:00:00+00:00",
        "url": "https://example.com/stars",
        "body": "Stars shine at night.",
        "author": "B",
        "category": "science",
    },
]
"""Two articles of a small MultiHop-RAG corpus, one title with HTML entities."""
QUESTIONS = [
    {
        "query": "What rose and what shines,\n\nas reported by The Verge and TechCrunch?",
        "answer": "Rivers and stars",
        "question_type": "comparison_query",
        "evidence_list": [{"url": "https://example.com/rivers"}, {"url": "https://example.com/stars"}],
    },
    {"query": "Who won?", "answer": "Insufficient information.", "question_type": "null_query", "evidence_list": []},
]
"""Questions about the articles of ARTICLES, in the form of the MultiHop-RAG question file."""


class FakeServer:
    """Serve the two MultiHop-RAG files from memory and count the requests."""

    def __init__(self) -> None:
        self.files = {
            "corpus.json": json.dumps(ARTICLES).encode(),
            "MultiHopRAG.json": json.dumps(QUESTIONS).encode(),
        }
        self.requests: list[str] = []

    def fetch(self, url: str) -> bytes:
        """Return the bytes of the file that the URL names."""
        self.requests.append(url)
        return self.files[url.removeprefix(f"{MULTIHOP_RAG_URL}/")]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    """Provide the fake server, with the pinned hashes of its files."""
    fake = FakeServer()
    for constant, name in (("MULTIHOP_RAG_CORPUS", "corpus.json"), ("MULTIHOP_RAG_QUERIES", "MultiHopRAG.json")):
        monkeypatch.setattr(download, constant, (name, hashlib.sha256(fake.files[name]).hexdigest()))
    return fake


def test_ensure_dataset_builds_the_documents_and_the_answered_questions(tmp_path: Path, server: FakeServer) -> None:
    dataset = tmp_path / "multihop-rag-v1"

    assert ensure_dataset(dataset, server.fetch) is True

    assert sorted(path.name for path in (dataset / "data").iterdir()) == ["rivers-rise-again.txt", "stars-shine.txt"]
    assert (dataset / "data" / "rivers-rise-again.txt").read_text() == (
        "Rivers 'rise' again\nThe Verge, 2023-10-01T10:00:00+00:00\n\nRivers rose across the valley.\n"
    )
    [task] = load_tasks(dataset)
    assert task.expected == ["rivers-rise-again.txt", "stars-shine.txt"]
    assert task.question == "What rose and what shines, as reported by The Verge and TechCrunch?"
    assert task.group == "comparison"
    assert load_language(dataset) == "en"
    assert not (tmp_path / ".multihop-rag-v1.partial").exists()


def test_ensure_dataset_builds_the_same_dataset_each_time(tmp_path: Path, server: FakeServer) -> None:
    ensure_dataset(tmp_path / "first" / "multihop-rag-v1", server.fetch)
    ensure_dataset(tmp_path / "second" / "multihop-rag-v1", server.fetch)

    first = dataset_fingerprint(tmp_path / "first" / "multihop-rag-v1")
    assert first == dataset_fingerprint(tmp_path / "second" / "multihop-rag-v1")


def test_ensure_dataset_does_nothing_when_the_dataset_is_there(tmp_path: Path, server: FakeServer) -> None:
    dataset = tmp_path / "multihop-rag-v1"
    ensure_dataset(dataset, server.fetch)
    server.requests.clear()

    assert ensure_dataset(dataset, server.fetch) is False
    assert server.requests == []


def test_ensure_dataset_ignores_a_dataset_that_cannot_be_downloaded(tmp_path: Path, server: FakeServer) -> None:
    assert ensure_dataset(tmp_path / "wiki-v1", server.fetch) is False
    assert server.requests == []


def test_ensure_dataset_rejects_a_file_with_another_hash(tmp_path: Path, server: FakeServer) -> None:
    server.files["corpus.json"] = b"[]"

    with pytest.raises(ValueError, match="another SHA-256"):
        ensure_dataset(tmp_path / "multihop-rag-v1", server.fetch)

    assert not (tmp_path / "multihop-rag-v1").exists()


def test_ensure_dataset_starts_again_after_a_broken_download(tmp_path: Path, server: FakeServer) -> None:
    (tmp_path / ".multihop-rag-v1.partial" / "data").mkdir(parents=True)

    assert ensure_dataset(tmp_path / "multihop-rag-v1", server.fetch) is True


def test_ensure_dataset_refuses_a_folder_without_tasks(tmp_path: Path, server: FakeServer) -> None:
    (tmp_path / "multihop-rag-v1").mkdir()

    with pytest.raises(ValueError, match="Delete it to download it again"):
        ensure_dataset(tmp_path / "multihop-rag-v1", server.fetch)


def test_main_rejects_an_unknown_dataset(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        main(["wiki-v1"])

    assert "Not a downloadable dataset: wiki-v1" in capsys.readouterr().err
