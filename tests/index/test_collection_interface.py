from collections.abc import Iterable, Set

from conftest import ConstantEmbeddingProvider, WordTokenizer

from ostra.documents.document import Document
from ostra.documents.document_record import DocumentRecord
from ostra.embedding.embedding_model_registry import MXBAI_EMBED_LARGE as MXBAI
from ostra.embedding.vector import Vector
from ostra.index.chunk_match import ChunkMatch
from ostra.index.collection import Collection, SearchableCollection, WritableCollection
from ostra.index.sqlite.sqlite_collection import SqliteCollection
from ostra.indexing.embedded_chunk import EmbeddedChunk
from ostra.indexing.ingestion_pipeline import IngestionPipeline
from ostra.search.chunk_search_service import ChunkSearchService
from ostra.splitting.splitter_registry import SplitterRegistry
from ostra.splitting.text_splitter import TextSplitter


class RecordingIndex(WritableCollection):
    """Keep the saved documents in memory instead of a database."""

    def __init__(self) -> None:
        self.saved: dict[str, list[str]] = {}

    def stored_digests(self, document_id: str) -> set[str]:
        """Return no digests."""
        return set()

    def save_document(
        self, document: DocumentRecord, new_chunks: Iterable[EmbeddedChunk], current_digests: Set[str]
    ) -> None:
        """Remember the text of each chunk."""
        self.saved[document.document_id] = [chunk.text for chunk in new_chunks]


class FixedSearchIndex(SearchableCollection):
    """Return one fixed match, and remember the binary search flag of each search."""

    def __init__(self) -> None:
        self.binary_searches: list[bool] = []

    def search(self, query: Vector, limit: int, binary_search: bool = True) -> list[ChunkMatch]:
        """Return the same match for every query."""
        self.binary_searches.append(binary_search)
        return [ChunkMatch(document_id="a.txt", source="s", title="a", digest="d", text="hit", distance=0.1)]

    def search_document(self, query: Vector, document_id: str, limit: int) -> list[ChunkMatch]:
        """Return the same match for every document."""
        return [ChunkMatch(document_id=document_id, source="s", title="a", digest="d", text="hit", distance=0.1)]

    def documents_by_digest(self, digests: Iterable[str]) -> dict[str, list[DocumentRecord]]:
        """Return the document of the match for every digest."""
        return {digest: [DocumentRecord(document_id="a.txt", source="s", title="a")] for digest in digests}


def test_sqlite_collection__class__implements_the_full_interface() -> None:
    """Offer both the search and the write interface."""
    assert issubclass(SqliteCollection, Collection)


def test_ingestion_pipeline__in_memory_index__stores_chunks_without_sqlite() -> None:
    """Run the pipeline against any WritableCollection."""
    index = RecordingIndex()
    splitter = TextSplitter(chunk_size_tokens=10, chunk_overlap_tokens=0, count_tokens=WordTokenizer().count_tokens)
    pipeline = IngestionPipeline(
        collection=index,
        splitters=SplitterRegistry(default=splitter),
        embedding_provider=ConstantEmbeddingProvider(MXBAI),
        reindex=False,
    )

    pipeline.process_documents([Document(source="s", document_id="a.txt", title="a", text="alpha beta")])

    assert index.saved == {"a.txt": ["alpha beta"]}


def test_chunk_search_service__in_memory_index__returns_its_matches() -> None:
    """Search through any SearchableCollection."""
    service = ChunkSearchService(embedding_provider=ConstantEmbeddingProvider(MXBAI), collection=FixedSearchIndex())

    assert [match.text for match in service.search("q", limit=1)] == ["hit"]


def test_chunk_search_service__binary_search_off__passes_the_flag_to_the_index() -> None:
    """Ask the index for the full vector search when the service has the binary search off."""
    index = FixedSearchIndex()
    service = ChunkSearchService(
        embedding_provider=ConstantEmbeddingProvider(MXBAI), collection=index, binary_search=False
    )

    service.search("q", limit=1)

    assert index.binary_searches == [False]
