from collections.abc import Iterable, Set

from conftest import ConstantEmbeddingProvider, WordTokenizer

from ostra.embedding.catalog import MXBAI_EMBED_LARGE as MXBAI
from ostra.embedding.postprocessing import process_embedding
from ostra.embedding.vector import Vector
from ostra.ingestion.chunking import TextChunker
from ostra.ingestion.document import Document
from ostra.ingestion.normalization import normalize_chunk
from ostra.ingestion.pipeline import IngestionPipeline
from ostra.search import ChunkSearchService
from ostra.storage.model_index import ChunkSearchIndex, ChunkWriteIndex
from ostra.storage.records import ChunkMatch, DocumentRecord, EmbeddedChunk
from ostra.utils.hashing import hash_text

MARKED_VECTOR = Vector(MXBAI.model_id, (7.0,) * MXBAI.dimensions)
"""The vector that the test embedding hook returns, so that a test sees that the hook ran."""


class RecordingIndex(ChunkWriteIndex, ChunkSearchIndex):
    """Keep the saved chunks and the search queries in memory."""

    def __init__(self) -> None:
        self.chunks: list[EmbeddedChunk] = []
        self.queries: list[Vector] = []

    def stored_digests(self, document_id: str) -> set[str]:
        """Return no digests."""
        return set()

    def save_document(
        self, document: DocumentRecord, new_chunks: Iterable[EmbeddedChunk], current_digests: Set[str]
    ) -> None:
        """Remember each saved chunk."""
        self.chunks.extend(new_chunks)

    def search(self, query: Vector, limit: int, binary_search: bool = True) -> list[ChunkMatch]:
        """Remember the query and return no matches."""
        self.queries.append(query)
        return []


def test_normalize_chunk__any_text__returns_it_unchanged() -> None:
    """Leave the text as it is until the normalization is written."""
    assert normalize_chunk("  Mixed Case\ttext ") == "  Mixed Case\ttext "


def test_process_embedding__any_vector__returns_it_unchanged() -> None:
    """Leave the vector as it is until the processing is written."""
    assert process_embedding(MARKED_VECTOR) == MARKED_VECTOR


def test_process_documents__normalize_hook__hashes_embeds_and_stores_the_normalized_text() -> None:
    """Run every chunk through the normalization hook before it is hashed and stored."""
    index = RecordingIndex()

    _pipeline(index, normalize_chunk=str.upper).process_documents([_document("alpha beta")])

    assert [(chunk.text, chunk.digest) for chunk in index.chunks] == [("ALPHA BETA", hash_text("ALPHA BETA"))]


def test_process_documents__normalize_hook_returns_empty__skips_the_chunk() -> None:
    """Store nothing for a chunk that the normalization empties."""
    index = RecordingIndex()

    _pipeline(index, normalize_chunk=lambda text: "").process_documents([_document("alpha beta")])

    assert index.chunks == []


def test_process_documents__embedding_hook__stores_the_processed_vector() -> None:
    """Store the vector that the embedding hook returns."""
    index = RecordingIndex()

    _pipeline(index, process_embedding=lambda vector: MARKED_VECTOR).process_documents([_document("alpha beta")])

    assert [chunk.embedding for chunk in index.chunks] == [MARKED_VECTOR]


def test_search__embedding_hook__searches_with_the_processed_query_vector() -> None:
    """Process the query vector the same way as the stored chunk vectors."""
    index = RecordingIndex()
    service = ChunkSearchService(
        embedding_provider=ConstantEmbeddingProvider(MXBAI),
        model_index=index,
        process_embedding=lambda vector: MARKED_VECTOR,
    )

    service.search("q", limit=1)

    assert index.queries == [MARKED_VECTOR]


def _pipeline(index: RecordingIndex, **hooks: object) -> IngestionPipeline:
    """Build a pipeline with ten-word chunks, the constant provider and the given hooks."""
    chunker = TextChunker(chunk_size_tokens=10, chunk_overlap_tokens=0, count_tokens=WordTokenizer().count_tokens)
    return IngestionPipeline(
        model_index=index,
        chunker=chunker,
        embedding_provider=ConstantEmbeddingProvider(MXBAI),
        reindex=False,
        **hooks,
    )


def _document(text: str) -> Document:
    """Return a document with the given text."""
    return Document(source="s", document_id="a.txt", title="a", text=text)
