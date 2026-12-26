from collections.abc import Callable

import pytest
from conftest import ConstantEmbeddingProvider, WordTokenizer

from ostra.documents.document import Document
from ostra.embedding.embedding_model_registry import MXBAI_EMBED_LARGE
from ostra.index.sqlite.sqlite_collection import SqliteCollection
from ostra.index.sqlite.sqlite_vector_store import SqliteVectorStore
from ostra.indexing.chunk_normalization import normalize_chunk
from ostra.indexing.ingestion_pipeline import IngestionPipeline
from ostra.splitting.splitter_registry import SplitterRegistry
from ostra.splitting.text_splitter import TextSplitter
from ostra.utils.hashing import hash_text


@pytest.fixture
def index(store: SqliteVectorStore) -> SqliteCollection:
    """Provide the index of the mxbai model, which matches the constant provider."""
    return store.collection(MXBAI_EMBED_LARGE, create=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mixed CASE Straße", "Mixed CASE Straße"),
        ("café", "café"),
        ("one\r\ntwo\rthree\nfour", "one\ntwo\nthree\nfour"),
        ("a  b\t\tc d", "a b c d"),
        ("  \t padded \r\n", "padded"),
        (" \t\r\n ", ""),
    ],
    ids=["keeps-case", "nfc", "line-endings", "whitespace-runs", "strip-ends", "only-whitespace"],
)
def test_normalize_chunk__text__returns_the_normalized_text(text: str, expected: str) -> None:
    """Keep the case, compose to NFC, use newline endings, keep one space per whitespace run and strip the ends."""
    assert normalize_chunk(text) == expected


def test_process_documents__normalize_hook__hashes_and_stores_the_normalized_text(index: SqliteCollection) -> None:
    """Run every chunk through the normalization before it is hashed and stored."""
    _pipeline(index, str.upper).process_documents([_document("alpha beta")])

    assert index.stored_digests("a.txt") == {hash_text("ALPHA BETA")}


def test_process_documents__normalize_hook_returns_empty__skips_the_chunk(index: SqliteCollection) -> None:
    """Store nothing for a chunk that the normalization empties."""
    _pipeline(index, lambda text: "").process_documents([_document("alpha beta")])

    assert index.stored_digests("a.txt") == set()


def _pipeline(index: SqliteCollection, normalize: Callable[[str], str]) -> IngestionPipeline:
    """Build a pipeline with ten-word chunks, the constant provider and the given normalization."""
    splitter = TextSplitter(chunk_size_tokens=10, chunk_overlap_tokens=0, count_tokens=WordTokenizer().count_tokens)
    return IngestionPipeline(
        collection=index,
        splitters=SplitterRegistry(default=splitter),
        embedding_provider=ConstantEmbeddingProvider(MXBAI_EMBED_LARGE),
        reindex=False,
        normalize_chunk=normalize,
    )


def _document(text: str) -> Document:
    """Return a document with the given text."""
    return Document(source="s", document_id="a.txt", title="a", text=text)
