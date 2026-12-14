from collections.abc import Iterator
from pathlib import Path

from conftest import TEST_SPEC

from ostra.documents.document import Document
from ostra.documents.document_record import DocumentRecord
from ostra.documents.document_source import DocumentSource
from ostra.documents.file_system_source import FileSystemSource
from ostra.embedding.vector import Vector
from ostra.index.sqlite.sqlite_model_index import SqliteModelIndex
from ostra.indexing.document_cleanup import remove_missing_documents
from ostra.indexing.embedded_chunk import EmbeddedChunk


def store_file(index: SqliteModelIndex, path: Path) -> None:
    """Store one chunk of a file."""
    index.save_document(
        DocumentRecord(document_id=str(path), source="filesystem", title=path.name),
        [EmbeddedChunk(digest=f"digest-{path.name}", text="text", embedding=Vector(TEST_SPEC.model_id, (1.0,) * 4))],
        current_digests={f"digest-{path.name}"},
    )


class SilentSource(DocumentSource):
    """Offer no documents and own none, as a source that does not support removal."""

    def stream_documents(self) -> Iterator[Document]:
        """Offer nothing."""
        return iter(())


def test_remove_missing_documents__owned_and_not_processed__removes_it(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Remove an owned file that the run did not process, and keep the processed one."""
    store_file(index, tmp_path / "kept.txt")
    store_file(index, tmp_path / "deleted.txt")

    removed = remove_missing_documents(index, [FileSystemSource([tmp_path])], {str(tmp_path / "kept.txt")})

    assert removed == [str(tmp_path / "deleted.txt")]
    assert [document.title for document in index.stored_documents()] == ["kept.txt"]


def test_remove_missing_documents__no_source_owns_it__keeps_it(index: SqliteModelIndex, tmp_path: Path) -> None:
    """Keep a file that no source owns, such as a file of a folder that the run did not read."""
    store_file(index, tmp_path / "other" / "a.txt")

    removed = remove_missing_documents(index, [FileSystemSource([tmp_path / "notes"]), SilentSource()], set())

    assert removed == []
    assert len(index.stored_documents()) == 1
