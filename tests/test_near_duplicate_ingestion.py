from conftest import TEST_SPEC, ConstantEmbeddingProvider, WordTokenizer
from test_near_duplicate_detector import EDITED_TEXT, TEXT, UNRELATED_TEXT

from ostra.models.document import Document
from ostra.models.document_record import DocumentRecord
from ostra.models.near_duplicate_chunk import NearDuplicateChunk
from ostra.repositories.sqlite.sqlite_chunk_store import SqliteChunkStore
from ostra.repositories.sqlite.sqlite_model_index import SqliteModelIndex
from ostra.services.ingestion.indexing_service import build_detector
from ostra.services.ingestion.ingestion_pipeline import IngestionPipeline
from ostra.services.ingestion.text_chunker import TextChunker
from ostra.utils.hashing import hash_text


class CountingProvider(ConstantEmbeddingProvider):
    """Return a fixed vector and record each embedded text."""

    def __init__(self) -> None:
        super().__init__(TEST_SPEC)
        self.calls: list[str] = []

    def _embed(self, text: str) -> list[float]:
        """Record the text without its document prefix."""
        self.calls.append(text.removeprefix(self._spec.document_prefix))
        return super()._embed(text)


class Run:
    """Run the pipeline once, as ostra index does: load the detector from the index, then process documents."""

    def __init__(
        self, index: SqliteModelIndex, detection: bool = True, reindex: bool = False, chunk_size_tokens: int = 510
    ) -> None:
        self.provider = CountingProvider()
        self.events: list[NearDuplicateChunk] = []
        self._pipeline = IngestionPipeline(
            model_index=index,
            chunker=TextChunker(
                chunk_size_tokens=chunk_size_tokens, chunk_overlap_tokens=0, count_tokens=WordTokenizer().count_tokens
            ),
            embedding_provider=self.provider,
            reindex=reindex,
            detector=build_detector(index, threshold=0.85) if detection else None,
            on_near_duplicate=self.events.append,
        )

    def process(self, *documents: tuple[str, str]) -> Run:
        """Process documents given as (document ID, text) pairs."""
        self._pipeline.process_documents(
            [Document("notes", document_id, document_id, text) for document_id, text in documents]
        )
        return self


def test_process_documents__exact_copy_in_other_document__is_not_embedded_or_stored(index: SqliteModelIndex) -> None:
    """Skip a chunk that another document already has, although its digest is new for the document."""
    run = Run(index).process(("a.txt", TEXT), ("b.txt", TEXT))

    assert run.provider.calls == [TEXT]
    assert index.stored_digests("b.txt") == set()


def test_process_documents__copy_with_small_edits__is_not_embedded_or_stored(index: SqliteModelIndex) -> None:
    """Skip a chunk that is almost the same as a chunk of another document."""
    run = Run(index).process(("a.txt", TEXT), ("b.txt", EDITED_TEXT))

    assert run.provider.calls == [TEXT]
    assert index.stored_digests("b.txt") == set()


def test_process_documents__unrelated_text__is_stored(index: SqliteModelIndex) -> None:
    """Store a chunk that is not like any stored chunk."""
    run = Run(index).process(("a.txt", TEXT), ("b.txt", UNRELATED_TEXT))

    assert run.provider.calls == [TEXT, UNRELATED_TEXT]
    assert index.stored_digests("b.txt") == {hash_text(UNRELATED_TEXT)}


def test_process_documents__near_duplicate__emits_event_with_chunk_match_and_similarity(
    index: SqliteModelIndex,
) -> None:
    """Report the skipped chunk, its position, the matched document and the estimated similarity."""
    run = Run(index, chunk_size_tokens=200).process(("a.txt", TEXT), ("b.txt", f"{UNRELATED_TEXT} {EDITED_TEXT}"))

    assert len(run.events) == 1
    event = run.events[0]
    assert (event.document_id, event.chunk_number, event.text, event.matched_document_id) == (
        "b.txt",
        2,
        EDITED_TEXT,
        "a.txt",
    )
    assert 0.85 <= event.similarity < 1.0
    assert index.stored_digests("b.txt") == {hash_text(UNRELATED_TEXT)}


def test_process_documents__original_stored_in_same_run__later_copy_is_skipped(index: SqliteModelIndex) -> None:
    """Compare with the chunks stored earlier in the same run, not only with the chunks of earlier runs."""
    run = Run(index).process(("a.txt", TEXT), ("b.txt", TEXT), ("c.txt", EDITED_TEXT))

    assert [event.document_id for event in run.events] == ["b.txt", "c.txt"]


def test_process_documents__next_run__detects_the_skipped_chunk_again(index: SqliteModelIndex) -> None:
    """Check a skipped chunk again on the next run, because nothing is stored for it."""
    Run(index).process(("a.txt", TEXT), ("b.txt", EDITED_TEXT))

    run = Run(index).process(("a.txt", TEXT), ("b.txt", EDITED_TEXT))

    assert run.provider.calls == []
    assert [event.document_id for event in run.events] == ["b.txt"]


def test_process_documents__original_deleted__skipped_chunk_is_stored_on_next_run(index: SqliteModelIndex) -> None:
    """Store the copy once the chunk that it matched is gone."""
    Run(index).process(("a.txt", TEXT), ("b.txt", EDITED_TEXT))
    index.save_document(DocumentRecord("a.txt", "notes", "a.txt"), [], current_digests=set())

    run = Run(index).process(("b.txt", EDITED_TEXT))

    assert run.events == []
    assert index.stored_digests("b.txt") == {hash_text(EDITED_TEXT)}


def test_process_documents__original_edited_in_same_run__copy_compares_with_the_new_version(
    index: SqliteModelIndex,
) -> None:
    """Forget the deleted chunk of a document, so that a later document does not match it."""
    Run(index).process(("a.txt", TEXT))

    run = Run(index).process(("a.txt", UNRELATED_TEXT), ("b.txt", TEXT))

    assert run.events == []
    assert index.stored_digests("b.txt") == {hash_text(TEXT)}


def test_process_documents__document_edited__stores_the_new_version(index: SqliteModelIndex) -> None:
    """Store an edited chunk, although it is almost the same as the old version of the same document."""
    Run(index).process(("a.txt", TEXT))

    run = Run(index).process(("a.txt", EDITED_TEXT))

    assert run.events == []
    assert index.stored_digests("a.txt") == {hash_text(EDITED_TEXT)}


def test_process_documents__reindex__keeps_one_of_two_stored_near_duplicates(index: SqliteModelIndex) -> None:
    """Keep one copy when two near-duplicates were stored before the detection and every chunk is checked again.

    The first document compares with the stored chunk of the second one, so the first is skipped and the second stays.
    """
    Run(index, detection=False).process(("a.txt", TEXT), ("b.txt", EDITED_TEXT))

    run = Run(index, reindex=True).process(("a.txt", TEXT), ("b.txt", EDITED_TEXT))

    assert [(event.document_id, event.matched_document_id) for event in run.events] == [("a.txt", "b.txt")]
    assert index.stored_digests("a.txt") == set()
    assert index.stored_digests("b.txt") == {hash_text(EDITED_TEXT)}


def test_process_documents__detection_off__stores_the_copy(index: SqliteModelIndex) -> None:
    """Store every chunk when the detection is off."""
    run = Run(index, detection=False).process(("a.txt", TEXT), ("b.txt", TEXT))

    assert run.provider.calls == [TEXT, TEXT]
    assert run.events == []
    assert index.stored_digests("b.txt") == {hash_text(TEXT)}


def test_process_documents__chunk_stored__stores_its_signature(index: SqliteModelIndex) -> None:
    """Store the signature of each stored chunk, so that the next run can load it."""
    Run(index).process(("a.txt", TEXT))

    records = index.signature_records()

    assert [(record.document_id, record.digest, len(record.signature or b"")) for record in records] == [
        ("a.txt", hash_text(TEXT), 512)
    ]


def test_build_detector__chunk_without_signature__computes_and_stores_it(index: SqliteModelIndex) -> None:
    """Compute the signature of a chunk that was stored before the detection existed, once."""
    Run(index, detection=False).process(("a.txt", TEXT))
    assert [record.signature for record in index.signature_records()] == [None]

    run = Run(index).process(("b.txt", TEXT))

    assert [event.document_id for event in run.events] == ["b.txt"]
    assert [len(record.signature or b"") for record in index.signature_records()] == [512]


def _chunks_table(store: SqliteChunkStore) -> str:
    """Return the name of the chunk table of the test model."""
    query = "SELECT chunks_table FROM model_indexes WHERE model_id = ?"
    return store.connect().execute(query, (TEST_SPEC.model_id,)).fetchone()[0]


def _columns(store: SqliteChunkStore, table: str) -> set[str]:
    """Return the column names of a table."""
    return {row[1] for row in store.connect().execute(f"PRAGMA table_info({table})")}


def test_model_index__chunk_table_without_signature_column__adds_the_column(store: SqliteChunkStore) -> None:
    """Add the signature column to a chunk table from an earlier version, and keep its chunks."""
    index = store.model_index(TEST_SPEC, create=True)
    Run(index, detection=False).process(("a.txt", TEXT))
    table = _chunks_table(store)
    store.connect().execute(f"ALTER TABLE {table} DROP COLUMN signature")

    reopened = store.model_index(TEST_SPEC, create=True)

    columns = _columns(store, table)
    assert "signature" in columns
    assert reopened.stored_digests("a.txt") == {hash_text(TEXT)}


def test_model_index__read_only_open__does_not_add_the_column(store: SqliteChunkStore) -> None:
    """Change no schema when the index is opened for search only."""
    store.model_index(TEST_SPEC, create=True)
    table = _chunks_table(store)
    store.connect().execute(f"ALTER TABLE {table} DROP COLUMN signature")

    store.model_index(TEST_SPEC, create=False)

    assert "signature" not in _columns(store, table)
