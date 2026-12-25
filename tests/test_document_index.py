import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_fake_model

import ostra
from ostra.embedding import embedding_model_factory
from ostra.embedding.embedding_model_spec import EmbeddingModelSpec
from ostra.index.collection import Collection


class RecordingStore(ostra.VectorStore):
    """Stand in for another database: it records the calls and keeps the chunks in a store of its own."""

    def __init__(self, database_path: Path) -> None:
        self.calls: list[str] = []
        self._store = ostra.SqliteVectorStore(database_path)

    def collection(self, spec: EmbeddingModelSpec, create: bool) -> Collection:
        """Record the call and return the index."""
        self.calls.append("create" if create else "open")
        return self._store.collection(spec, create)

    def close(self) -> None:
        """Record the call and close the store."""
        self.calls.append("close")
        self._store.close()


@pytest.fixture(autouse=True)
def built_models(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the embedding model with the fake model, and record each time that one is built."""
    built: list[str] = []

    def build(config: object) -> object:
        built.append("model")
        return make_fake_model()

    monkeypatch.setattr(embedding_model_factory, "build_embedding_model", build)
    return built


@pytest.fixture
def index(tmp_path: Path) -> ostra.Index:
    """Provide an index on an empty SQLite database."""
    return ostra.Index(ostra.SqliteVectorStore(tmp_path / "triage.db"))


def ticket(ticket_id: str, text: str) -> ostra.Document:
    """Build a ticket."""
    return ostra.Document(source="tickets", document_id=ticket_id, title=ticket_id, text=text)


def found(index: ostra.Index) -> list[tuple[str, str]]:
    """Search the index, and return the document ID and the text of each result in document order."""
    return sorted((result.document.document_id, result.text) for result in index.search("login"))


def test_public_interface__index__has_only_embed_and_search() -> None:
    """Offer embed and search as the only public methods, and no public function besides."""
    assert [name for name in vars(ostra.Index) if not name.startswith("_")] == ["embed", "search"]
    assert all(isinstance(getattr(ostra, name), type) for name in ostra.__all__)


def test_embed__another_document_later__keeps_the_first(index: ostra.Index) -> None:
    """Add to the index with each call, so that a caller can embed one ticket at a time."""
    index.embed([ticket("T-1", "login fails")])

    index.embed([ticket("T-2", "page is slow")])

    assert found(index) == [("T-1", "login fails"), ("T-2", "page is slow")]


def test_embed__known_document_id__replaces_its_text(index: ostra.Index) -> None:
    """Replace the chunks of a document that is stored under the same ID."""
    index.embed([ticket("T-1", "login fails")])

    index.embed([ticket("T-1", "login works again")])

    assert found(index) == [("T-1", "login works again")]


def test_index__another_vector_store__uses_and_closes_it(tmp_path: Path) -> None:
    """Work with any VectorStore, and close it after each call."""
    store = RecordingStore(tmp_path / "triage.db")
    index = ostra.Index(store)

    index.embed([ticket("T-1", "login fails")])

    assert found(index) == [("T-1", "login fails")]
    assert store.calls == ["create", "close", "open", "close"]


def test_index__several_calls__build_the_model_once(index: ostra.Index, built_models: list[str]) -> None:
    """Keep the embedding model between calls."""
    index.embed([ticket("T-1", "login fails")])
    index.search("login")

    assert built_models == ["model"]


def test_search__nothing_embedded__raises(index: ostra.Index) -> None:
    """Report a database without an index instead of returning no results."""
    with pytest.raises(RuntimeError):
        index.search("login")


def test_import__ostra__does_not_load_the_slow_modules() -> None:
    """Keep import ostra fast, because the ostra command imports it before it can handle Ctrl-C."""
    code = "import sys, ostra; print(sorted({'pydantic', 'ollama', 'numpy', 'sqlite_vec'} & sys.modules.keys()))"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "[]"
