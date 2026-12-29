import pytest
from conftest import TEST_SPEC, ConstantEmbeddingProvider

from ostra.documents.document_record import DocumentRecord
from ostra.embedding.vector import Vector
from ostra.index.sqlite.sqlite_collection import SqliteCollection
from ostra.indexing.embedded_chunk import EmbeddedChunk
from ostra.search import chunk_search_service
from ostra.search.chunk_search_service import ChunkSearchService
from ostra.utils.hashing import hash_text

NEAR = [0.5, 0.5, 0.5, 0.5]
"""The vector of the query, so a chunk with it has the distance 0."""
FAR = [0.5, 0.5, 0.5, -0.5]
"""A vector with the cosine distance 0.5 to the query."""


def store(index: SqliteCollection, document_id: str, text: str, values: list[float]) -> None:
    """Store a document with one chunk."""
    chunk = EmbeddedChunk(digest=hash_text(text), text=text, embedding=Vector(TEST_SPEC.model_id, tuple(values)))
    index.save_document(DocumentRecord(document_id, "notes", document_id), [chunk], current_digests={chunk.digest})


def search(
    index: SqliteCollection, limit: int, max_distance: float | None = None, binary_search: bool = True
) -> list[tuple[str, list[str]]]:
    """Search the index, and return the text and the document IDs of each result."""
    service = ChunkSearchService(ConstantEmbeddingProvider(TEST_SPEC), index, binary_search)
    return [
        (result.text, [document.document_id for document in result.documents])
        for result in service.search("query", limit=limit, max_distance=max_distance)
    ]


def test_search__same_text_in_several_documents__is_one_result_with_all_of_them(index: SqliteCollection) -> None:
    """Return a shared text once and name its documents in order, also those beyond the limit."""
    for document_id in ("c.txt", "a.txt", "b.txt"):
        store(index, document_id, "copy", NEAR)

    assert search(index, limit=1) == [("copy", ["a.txt", "b.txt", "c.txt"])]


@pytest.mark.parametrize("binary_search", [True, False])
def test_search__more_copies_than_the_limit__still_fills_the_limit(
    index: SqliteCollection, binary_search: bool
) -> None:
    """Look past the copies, so that they do not take the places of other texts."""
    copies = [f"copy{number:02}.txt" for number in range(30)]
    for document_id in copies:
        store(index, document_id, "copy", NEAR)
    store(index, "other.txt", "other", FAR)

    assert search(index, limit=2, binary_search=binary_search) == [("copy", copies), ("other", ["other.txt"])]


def test_search__almost_the_same_text__stays_separate(index: SqliteCollection) -> None:
    """Group only identical texts, because one word can change the meaning."""
    store(index, "a.txt", "The supplier is liable.", NEAR)
    store(index, "b.txt", "The supplier is not liable.", FAR)

    assert [documents for _, documents in search(index, limit=5)] == [["a.txt"], ["b.txt"]]


def test_search__max_distance__drops_the_far_results(index: SqliteCollection) -> None:
    """Keep only the results within the largest accepted distance."""
    store(index, "near.txt", "near", NEAR)
    store(index, "far.txt", "far", FAR)

    assert search(index, limit=5, max_distance=0.1) == [("near", ["near.txt"])]


def test_search__copies_fill_every_fetched_chunk__stops_at_the_maximum(
    index: SqliteCollection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return the texts found so far when the search reached the most chunks that it may read."""
    monkeypatch.setattr(chunk_search_service, "MAX_FETCHED_CHUNKS", 4)
    for number in range(10):
        store(index, f"copy{number}.txt", "copy", NEAR)
    store(index, "other.txt", "other", FAR)

    assert [text for text, _ in search(index, limit=2)] == ["copy"]


def test_search__empty_index__returns_nothing(index: SqliteCollection) -> None:
    """Return no result when nothing is stored."""
    assert search(index, limit=5) == []


def test_search_document__other_documents_closer__returns_only_its_chunks(index: SqliteCollection) -> None:
    """Find the chunks of the document past any number of closer ones, and name only this document."""
    for number in range(30):
        store(index, f"near{number}.txt", f"near {number}", NEAR)
    store(index, "a.txt", "shared", FAR)
    store(index, "given.txt", "shared", FAR)
    service = ChunkSearchService(ConstantEmbeddingProvider(TEST_SPEC), index)

    results = service.search_document("query", "given.txt", limit=5)

    assert [(result.text, result.document.document_id, result.other_documents) for result in results] == [
        ("shared", "given.txt", ())
    ]
    assert results[0].distance == pytest.approx(0.5)
    assert service.search_document("query", "given.txt", limit=5, max_distance=0.1) == []


def test_search_document__several_chunks__are_nearest_first_up_to_the_limit(index: SqliteCollection) -> None:
    """Rank the chunks of the document by distance and stop at the limit."""
    chunks = [
        EmbeddedChunk(digest=hash_text(text), text=text, embedding=Vector(TEST_SPEC.model_id, tuple(values)))
        for text, values in (("far", FAR), ("near", NEAR))
    ]
    index.save_document(DocumentRecord("a.txt", "notes", "a"), chunks, {chunk.digest for chunk in chunks})
    service = ChunkSearchService(ConstantEmbeddingProvider(TEST_SPEC), index)

    assert [result.text for result in service.search_document("query", "a.txt", limit=2)] == ["near", "far"]
    assert [result.text for result in service.search_document("query", "a.txt", limit=1)] == ["near"]
