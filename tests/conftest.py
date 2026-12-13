import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from ostra.cli import commands
from ostra.enums.embedding_provider_name import EmbeddingProviderName
from ostra.models.embedding_model_registry import MXBAI_EMBED_LARGE
from ostra.models.embedding_model_spec import EmbeddingModelSpec
from ostra.providers.embeddings.embedding_provider import EmbeddingProvider
from ostra.providers.tokenizers.tokenizer import Tokenizer
from ostra.repositories.sqlite.sqlite_chunk_store import SqliteChunkStore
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

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Return the start and end of each word of the text."""
        return [match.span() for match in re.finditer(r"\S+", text)]


class ConstantEmbeddingProvider(EmbeddingProvider):
    """Return the same vector for every text, with the dimensions of the model."""

    def _embed(self, text: str) -> list[float]:
        """Return a fixed vector."""
        return [0.5] * self._spec.dimensions


def make_fake_model(spec: EmbeddingModelSpec = MXBAI_EMBED_LARGE) -> EmbeddingModel:
    """Stand in for the Ollama model, so that a test calls no server and downloads no tokenizer."""
    return EmbeddingModel(spec=spec, provider=ConstantEmbeddingProvider(spec), tokenizer=WordTokenizer())


TEST_SPEC = make_spec("test-model", 4)
"""A small embedding model with 4 dimensions for the tests."""
