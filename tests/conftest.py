from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlite_vec

from ostra.cli import commands
from ostra.enums.embedding_provider_name import EmbeddingProviderName
from ostra.models.embedding_model_registry import MXBAI_EMBED_LARGE
from ostra.models.embedding_model_spec import EmbeddingModelSpec
from ostra.providers.embeddings.embedding_provider import EmbeddingProvider
from ostra.providers.tokenizers.tokenizer import Tokenizer
from ostra.repositories.sqlite.sqlite_chunk_store import SqliteChunkStore
from ostra.repositories.sqlite.sqlite_database import SqliteDatabase
from ostra.repositories.sqlite.sqlite_migrator import SQLITE_MIGRATIONS_DIRECTORY, SqliteMigrator
from ostra.repositories.sqlite.sqlite_model_index import SqliteModelIndex
from ostra.services.embedding.embedding_model import EmbeddingModel


@pytest.fixture(autouse=True)
def config_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Send the config file that the commands save to a temporary file, so that no test changes the real one."""
    config_path = tmp_path / "config" / "config.json"
    monkeypatch.setattr(commands, "default_config_path", lambda: config_path)
    return config_path


@pytest.fixture
def index(store: SqliteChunkStore) -> SqliteModelIndex:
    """Provide the index of the small test model."""
    return store.model_index(TEST_SPEC, create=True)


@pytest.fixture
def store(database_path: Path) -> Iterator[SqliteChunkStore]:
    """Provide an open store and close it after the test."""
    with SqliteChunkStore.open(database_path) as opened:
        yield opened


@pytest.fixture
def database_path(tmp_path: Path) -> Path:
    """Provide the location of the SQLite database file for a test."""
    return tmp_path / "ostra.db"


def make_spec(
    model_id: str,
    dimensions: int,
    provider: EmbeddingProviderName = EmbeddingProviderName.OLLAMA,
    provider_model: str | None = None,
    default_chunk_size_tokens: int = 510,
    query_prefix: str = "",
    document_prefix: str = "",
) -> EmbeddingModelSpec:
    """Build a model spec for a test. A small vector keeps the tests light."""
    return EmbeddingModelSpec(
        model_id=model_id,
        provider=provider,
        provider_model=provider_model or f"{model_id}:latest",
        dimensions=dimensions,
        max_tokens=512,
        special_tokens=2,
        default_chunk_size_tokens=default_chunk_size_tokens,
        tokenizer_file="mxbai-embed-large-v1/tokenizer.json",
        query_prefix=query_prefix,
        document_prefix=document_prefix,
    )


class WordTokenizer(Tokenizer):
    """Count each word as one token."""

    def count_tokens(self, text: str) -> int:
        """Return the number of words in the text."""
        return len(text.split())


class ConstantEmbeddingProvider(EmbeddingProvider):
    """Return the same vector for every text, with the dimensions of the model."""

    def _embed(self, text: str) -> list[float]:
        """Return a fixed vector."""
        return [0.5] * self._spec.dimensions


def make_fake_model(spec: EmbeddingModelSpec = MXBAI_EMBED_LARGE) -> EmbeddingModel:
    """Stand in for the Ollama model, so that a test calls no server and downloads no tokenizer."""
    return EmbeddingModel(spec=spec, provider=ConstantEmbeddingProvider(spec), tokenizer=WordTokenizer())


def build_legacy_database(database_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Create a database at migration 005 with one file, one chunk and its vector."""
    old_migrations = tmp_path / "old_migrations"
    old_migrations.mkdir()
    for migration in sorted(SQLITE_MIGRATIONS_DIRECTORY.glob("00[1-5]_*.sql")):
        (old_migrations / migration.name).write_text(migration.read_text())

    monkeypatch.setattr("ostra.repositories.sqlite.sqlite_migrator.SQLITE_MIGRATIONS_DIRECTORY", old_migrations)
    database = SqliteDatabase(database_path)
    database.ensure_database()
    SqliteMigrator(database).migrate()
    connection = database.connect()
    connection.execute("INSERT INTO files (file_path, digest) VALUES ('/notes/a.txt', 'file-digest')")
    connection.execute(
        "INSERT INTO file_chunks (file_path, digest, chunk_text) VALUES ('/notes/a.txt', 'c1', 'legacy')"
    )
    rowid = connection.execute("SELECT rowid FROM file_chunks").fetchone()[0]
    vector = [1.0] + [0.0] * 1023
    connection.execute(
        "INSERT INTO chunk_vectors (rowid, embedding) VALUES (?, ?)", (rowid, sqlite_vec.serialize_float32(vector))
    )
    connection.commit()
    database.close()
    monkeypatch.undo()


TEST_SPEC = make_spec("test-model", 4)
"""A small embedding model with 4 dimensions for the tests."""
