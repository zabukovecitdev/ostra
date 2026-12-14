import shutil
from pathlib import Path

import pytest

from ostra.documents.document import Document
from ostra.documents.document_record import DocumentRecord
from ostra.documents.file_system_source import FileSystemSource
from ostra.embedding.embedding_model_registry import MXBAI_EMBED_LARGE
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.embedding.vector import Vector
from ostra.index.sqlite.sqlite_chunk_store import SqliteChunkStore
from ostra.index.sqlite.sqlite_model_index import SqliteModelIndex
from ostra.indexing.embedded_chunk import EmbeddedChunk
from ostra.indexing.ingestion_pipeline import IngestionPipeline
from ostra.indexing.ingestion_runner import run_ingestion
from ostra.indexing.processed_document import ProcessedDocument
from ostra.splitting.splitter import Splitter
from ostra.splitting.splitter_registry import SplitterRegistry
from ostra.splitting.text_splitter import TextSplitter
from ostra.utils.hashing import hash_text

DATA_DIRECTORY = Path(__file__).parent.parent / "data"
"""Folder of the sample files of the tests."""


@pytest.fixture
def index(store: SqliteChunkStore) -> SqliteModelIndex:
    """Provide the index of the mxbai model, because the fake provider returns 1024 values."""
    return store.model_index(MXBAI_EMBED_LARGE, create=True)


def make_service(
    index: SqliteModelIndex,
    directory: Path,
    reindex: bool = False,
    chunk_size_tokens: int = 510,
    chunk_overlap_tokens: int = 50,
    embedding_provider: FakeEmbeddingProvider | None = None,
) -> FolderIngestion:
    """Build an ingestion that reads one directory and stores results through the index."""
    provider = embedding_provider or FakeEmbeddingProvider()
    pipeline = IngestionPipeline(
        model_index=index,
        splitters=SplitterRegistry(
            default=TextSplitter(
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                count_tokens=one_token_per_word,
            )
        ),
        embedding_provider=provider,
        reindex=reindex,
    )
    return FolderIngestion(directory, pipeline, provider)


class FakeEmbeddingProvider(EmbeddingProvider):
    """Return a 1024-value vector that depends on the text length and count the calls."""

    def __init__(self) -> None:
        super().__init__(MXBAI_EMBED_LARGE)
        self.calls: list[str] = []

    def _embed(self, text: str) -> list[float]:
        """Record the text without its document prefix and return a vector for it."""
        self.calls.append(text.removeprefix(self._spec.document_prefix))
        return [float(len(text))] + [0.5] * 1023


def one_token_per_word(word: str) -> int:
    """Count each word as one token so that the budgets are easy to follow in the tests."""
    return 1


def stored_chunks(index: SqliteModelIndex, file_path: Path) -> set[str]:
    """Return the stored chunk digests of one file."""
    return index.stored_digests(str(file_path))


class FolderIngestion:
    """Run a pipeline on the files of one folder through the queue, as the application does."""

    def __init__(self, directory: Path, pipeline: IngestionPipeline, provider: FakeEmbeddingProvider) -> None:
        self._directory = directory
        self._pipeline = pipeline
        self.provider = provider

    def process_files(self) -> None:
        """Read the files of the folder and process them."""
        run_ingestion(FileSystemSource(directories=[self._directory]), self._pipeline)


def test_process_files__new_file__embeds_one_chunk(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Embed the words of a new file as one chunk when the file is shorter than the chunk size."""
    (tmp_path / "a.txt").write_text("alpha\nbeta\n")
    service = make_service(index, tmp_path)

    service.process_files()

    assert service.provider.calls == ["alpha beta"]


def test_process_files__new_file__saves_digest_of_each_chunk(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Save the digest of each chunk of the file."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("alpha\nbeta\n")

    make_service(index, tmp_path).process_files()

    assert stored_chunks(index, file_path) == {hash_text("alpha beta")}


def test_process_files__identical_chunks__embeds_the_chunk_once(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Embed a repeated chunk only once within one file."""
    (tmp_path / "a.txt").write_text("same\nsame\n")
    service = make_service(index, tmp_path, chunk_size_tokens=1, chunk_overlap_tokens=0)

    service.process_files()

    assert service.provider.calls == ["same"]


def test_process_files__overlapping_chunks__embeds_each_chunk_with_overlap(
    index: SqliteModelIndex, tmp_path: Path
) -> None:
    """Embed each chunk, and start each chunk with the words that overlap the previous chunk."""
    (tmp_path / "a.txt").write_text("a b c d e\n")
    service = make_service(index, tmp_path, chunk_size_tokens=3, chunk_overlap_tokens=1)

    service.process_files()

    assert service.provider.calls == ["a b c", "c d e"]


def test_process_files__second_run_file_unchanged__embeds_nothing(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Embed no chunks on a second run when the file did not change."""
    (tmp_path / "a.txt").write_text("alpha\nbeta\n")
    service = make_service(index, tmp_path)
    service.process_files()
    service.provider.calls.clear()

    service.process_files()

    assert service.provider.calls == []


def test_process_files__run_stopped_after_first_chunk__resumes_at_next_chunk(
    index: SqliteModelIndex, tmp_path: Path
) -> None:
    """Skip the chunks that a stopped run already saved and process the remaining chunks."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("alpha\nbeta\ngamma\n")
    index.save_document(
        DocumentRecord(str(file_path), "filesystem", "a.txt"),
        [EmbeddedChunk(hash_text("alpha"), "alpha", Vector("mxbai-embed-large", (0.1,) * 1024))],
        current_digests={hash_text("alpha")},
    )

    service = make_service(index, tmp_path, chunk_size_tokens=1, chunk_overlap_tokens=0)

    service.process_files()

    assert service.provider.calls == ["beta", "gamma"]


def test_process_files__chunk_changed__embeds_only_the_changed_chunk(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Embed only the chunk whose content changed since the last run."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("alpha\nbeta\n")
    service = make_service(index, tmp_path, chunk_size_tokens=1, chunk_overlap_tokens=0)
    service.process_files()
    service.provider.calls.clear()
    file_path.write_text("alpha\nbeta changed\n")

    service.process_files()

    assert service.provider.calls == ["changed"]


def test_process_files__word_inserted_above__embeds_only_the_new_chunk(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Embed only the new chunk when a word is inserted above existing chunks."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("alpha\nbeta\n")
    service = make_service(index, tmp_path, chunk_size_tokens=1, chunk_overlap_tokens=0)
    service.process_files()
    service.provider.calls.clear()
    file_path.write_text("new\nalpha\nbeta\n")

    service.process_files()

    assert service.provider.calls == ["new"]


def test_process_files__file_got_shorter__deletes_digests_of_removed_chunks(
    index: SqliteModelIndex, tmp_path: Path
) -> None:
    """Delete the stored digests of chunks that the file no longer has."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("alpha\nbeta\ngamma\n")
    service = make_service(index, tmp_path, chunk_size_tokens=1, chunk_overlap_tokens=0)
    service.process_files()
    file_path.write_text("alpha\n")

    service.process_files()

    assert stored_chunks(index, file_path) == {hash_text("alpha")}


def test_process_files__reindex_and_unchanged_file__embeds_every_chunk_again(
    index: SqliteModelIndex, tmp_path: Path
) -> None:
    """Embed every chunk again on a reindex run even when the file did not change."""
    (tmp_path / "a.txt").write_text("alpha\nbeta\n")
    make_service(index, tmp_path).process_files()
    service = make_service(index, tmp_path, reindex=True)

    service.process_files()

    assert service.provider.calls == ["alpha beta"]


def test_process_files__reindex_and_identical_chunks__embeds_the_chunk_once(
    index: SqliteModelIndex, tmp_path: Path
) -> None:
    """Embed a repeated chunk only once on a reindex run."""
    (tmp_path / "a.txt").write_text("same\nsame\n")
    service = make_service(index, tmp_path, reindex=True, chunk_size_tokens=1, chunk_overlap_tokens=0)

    service.process_files()

    assert service.provider.calls == ["same"]


def test_process_files__reindex_and_chunk_removed__deletes_its_digest(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Delete the stored digest of a removed chunk on a reindex run."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("alpha\nbeta\n")
    make_service(index, tmp_path, chunk_size_tokens=1, chunk_overlap_tokens=0).process_files()
    file_path.write_text("alpha\n")

    make_service(index, tmp_path, reindex=True, chunk_size_tokens=1, chunk_overlap_tokens=0).process_files()

    assert stored_chunks(index, file_path) == {hash_text("alpha")}


def test_process_files__long_text_file__chunks_are_sized_and_overlap(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Split a long file into chunks of at most the chunk size, where each chunk overlaps the next."""
    file_path = tmp_path / "printing_press_history.txt"
    shutil.copy(DATA_DIRECTORY / "printing_press_history.txt", file_path)
    words = file_path.read_text().split()

    service = make_service(index, tmp_path, chunk_size_tokens=200, chunk_overlap_tokens=20)
    service.process_files()
    chunks = [text.split() for text in service.provider.calls]

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert all(previous[-20:] == current[:20] for previous, current in zip(chunks, chunks[1:], strict=False))
    assert chunks[-1][-10:] == words[-10:]
    assert len(stored_chunks(index, file_path)) == len(chunks)


def test_process_files__new_chunk__embeds_chunk_and_stores_vector(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Embed each new chunk and store its vector with the chunk digest."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("alpha\nbeta\n")
    provider = FakeEmbeddingProvider()

    make_service(index, tmp_path, embedding_provider=provider).process_files()

    assert provider.calls == ["alpha beta"]
    matches = index.search(Vector("mxbai-embed-large", tuple([10.0] + [0.5] * 1023)), limit=1)
    assert [(match.document_id, match.digest, match.text) for match in matches] == [
        (str(file_path), hash_text("alpha beta"), "alpha beta")
    ]
    assert matches[0].distance == pytest.approx(0.0, abs=1e-5)


def test_process_files__second_run_unchanged__does_not_embed_again(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Skip the embedding of chunks that a previous run already stored."""
    (tmp_path / "a.txt").write_text("alpha\nbeta\n")
    make_service(index, tmp_path).process_files()
    provider = FakeEmbeddingProvider()

    make_service(index, tmp_path, embedding_provider=provider).process_files()

    assert provider.calls == []


def test_process_files__reindex__embeds_every_chunk_again(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Embed every chunk again on a reindex run."""
    (tmp_path / "a.txt").write_text("alpha\nbeta\n")
    make_service(index, tmp_path).process_files()
    provider = FakeEmbeddingProvider()

    make_service(index, tmp_path, reindex=True, embedding_provider=provider).process_files()

    assert provider.calls == ["alpha beta"]


def test_process_documents__document_from_any_source__stores_chunks_under_its_id_with_source_and_title(
    index: SqliteModelIndex,
) -> None:
    """Store the chunks of a document that did not come from a file, with its source and title."""
    document = Document(source="notes", document_id="note://1", title="One", text="alpha beta")
    pipeline = IngestionPipeline(
        model_index=index,
        splitters=SplitterRegistry(
            default=TextSplitter(chunk_size_tokens=510, chunk_overlap_tokens=50, count_tokens=one_token_per_word)
        ),
        embedding_provider=FakeEmbeddingProvider(),
        reindex=False,
    )

    pipeline.process_documents([document])

    matches = index.search(Vector("mxbai-embed-large", tuple([10.0] + [0.5] * 1023)), limit=5)
    assert [(m.document_id, m.source, m.title, m.digest) for m in matches] == [
        ("note://1", "notes", "One", hash_text("alpha beta"))
    ]


def test_process_documents__callback_set__receives_each_document_id(index: SqliteModelIndex) -> None:
    """Call the callback with the ID of each document and its embedded chunks after it is processed."""
    seen: list[ProcessedDocument] = []
    pipeline = IngestionPipeline(
        model_index=index,
        splitters=SplitterRegistry(
            default=TextSplitter(chunk_size_tokens=510, chunk_overlap_tokens=50, count_tokens=one_token_per_word)
        ),
        embedding_provider=FakeEmbeddingProvider(),
        reindex=False,
        on_document_processed=seen.append,
    )
    documents = [Document("notes", f"note://{number}", "t", "text") for number in (1, 2)]

    pipeline.process_documents(documents)

    assert seen == [ProcessedDocument("note://1", embedded_chunks=1), ProcessedDocument("note://2", embedded_chunks=1)]


def test_process_documents__second_run__reports_unchanged_and_removed_chunks(index: SqliteModelIndex) -> None:
    """Report no change for an unchanged document, and the removed chunks of a shortened one."""
    seen: list[ProcessedDocument] = []
    splitter = TextSplitter(chunk_size_tokens=1, chunk_overlap_tokens=0, count_tokens=one_token_per_word)
    pipeline = IngestionPipeline(
        index,
        SplitterRegistry(default=splitter),
        FakeEmbeddingProvider(),
        reindex=False,
        on_document_processed=seen.append,
    )
    pipeline.process_documents(
        [Document("notes", "note://1", "t", "alpha beta"), Document("notes", "note://2", "t", "x")]
    )
    seen.clear()

    pipeline.process_documents([Document("notes", "note://1", "t", "alpha"), Document("notes", "note://2", "t", "x")])

    assert seen == [ProcessedDocument("note://1", removed_chunks=1), ProcessedDocument("note://2")]
    assert [document.changed for document in seen] == [True, False]


def test_process_documents__should_stop_after_one__processes_only_the_first(index: SqliteModelIndex) -> None:
    """Stop before the next document once should_stop returns True, and keep the finished one."""
    seen: list[ProcessedDocument] = []
    pipeline = IngestionPipeline(
        model_index=index,
        splitters=SplitterRegistry(
            default=TextSplitter(chunk_size_tokens=510, chunk_overlap_tokens=50, count_tokens=one_token_per_word)
        ),
        embedding_provider=FakeEmbeddingProvider(),
        reindex=False,
        on_document_processed=seen.append,
        should_stop=lambda: len(seen) == 1,
    )
    documents = [Document("notes", f"note://{number}", "t", f"text {number}") for number in (1, 2, 3)]

    processed = pipeline.process_documents(documents)

    assert (processed, [document.document_id for document in seen]) == (1, ["note://1"])
    assert index.stored_digests("note://1")
    assert not index.stored_digests("note://2")


def test_process_documents__embedding_fails_midway__keeps_finished_chunks_and_resumes(index: SqliteModelIndex) -> None:
    """Keep the chunks that were embedded before an error, and embed only the rest on the next run."""

    class FailingProvider(FakeEmbeddingProvider):
        def _embed(self, text: str) -> list[float]:
            if text == "gamma":
                raise RuntimeError("Ollama is down")
            return super()._embed(text)

    splitter = TextSplitter(chunk_size_tokens=1, chunk_overlap_tokens=0, count_tokens=one_token_per_word)
    document = Document("notes", "note://1", "t", "alpha beta gamma")
    failing = IngestionPipeline(index, SplitterRegistry(default=splitter), FailingProvider(), reindex=False)

    with pytest.raises(RuntimeError, match="Ollama is down"):
        failing.process_documents([document])
    provider = FakeEmbeddingProvider()
    IngestionPipeline(index, SplitterRegistry(default=splitter), provider, reindex=False).process_documents([document])

    assert provider.calls == ["gamma"]


def test_process_documents__callbacks__started_before_each_document_and_processed_after(
    index: SqliteModelIndex, tmp_path: Path
) -> None:
    """Call the started callback before each document is embedded and the processed callback after it."""
    events: list[str] = []
    pipeline = IngestionPipeline(
        model_index=index,
        splitters=SplitterRegistry(
            default=TextSplitter(chunk_size_tokens=510, chunk_overlap_tokens=0, count_tokens=one_token_per_word)
        ),
        embedding_provider=FakeEmbeddingProvider(),
        reindex=False,
        on_document_processed=lambda document: events.append(f"processed {document.document_id}"),
        on_document_started=lambda document_id: events.append(f"started {document_id}"),
    )
    documents = [
        Document(source="filesystem", document_id=f"doc{number}", title="t", text="words here") for number in (1, 2)
    ]

    pipeline.process_documents(documents)

    assert events == ["started doc1", "processed doc1", "started doc2", "processed doc2"]


def test_process_documents__file_path_id__gets_the_splitter_by_its_extension(index: SqliteModelIndex) -> None:
    """Ask for the splitter of each document by the extension of its ID, and an empty one when it has none."""
    extensions: list[str] = []

    class RecordingRegistry(SplitterRegistry):
        def get(self, extension: str) -> Splitter:
            extensions.append(extension)
            return super().get(extension)

    splitter = TextSplitter(chunk_size_tokens=510, chunk_overlap_tokens=0, count_tokens=one_token_per_word)
    pipeline = IngestionPipeline(index, RecordingRegistry(default=splitter), FakeEmbeddingProvider(), reindex=False)
    documents = [Document("filesystem", path, "t", "text") for path in ("/notes/a.md", "/notes/b.txt", "note://1")]

    pipeline.process_documents(documents)

    assert extensions == [".md", ".txt", ""]
