from dataclasses import replace
from pathlib import Path

import pytest
import sqlite_vec
from conftest import build_legacy_database, make_spec

from ostra.errors.model_index_mismatch_error import ModelIndexMismatchError
from ostra.models.document_record import DocumentRecord
from ostra.models.embedded_chunk import EmbeddedChunk
from ostra.models.embedding_model_registry import MXBAI_EMBED_LARGE
from ostra.models.vector import Vector
from ostra.repositories.sqlite.sqlite_chunk_store import SqliteChunkStore


def test_model_index__legacy_index_opened_for_writing__stores_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stamp the legacy index with the fingerprint of mxbai on the first write open, and refuse other settings later."""
    database_path = tmp_path / "ostra.db"
    build_legacy_database(database_path, tmp_path, monkeypatch)
    other = replace(MXBAI_EMBED_LARGE, provider_model="bge-m3:latest")

    with SqliteChunkStore.open(database_path) as store:
        store.model_index(MXBAI_EMBED_LARGE, create=True)
        with pytest.raises(ModelIndexMismatchError):
            store.model_index(other, create=True)


def test_model_index__index_created__has_own_vector_table_with_model_dimensions(tmp_path: Path) -> None:
    """Create a vector table that has the dimensions of the new model."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        store.model_index(make_spec("small", 3), create=True)
        row = store.connect().execute("SELECT vectors_table FROM model_indexes WHERE model_id = 'small'").fetchone()

        connection = store.connect()
        connection.execute(
            f"INSERT INTO {row[0]} (rowid, embedding) VALUES (1, ?)", (sqlite_vec.serialize_float32([1, 0, 0]),)
        )
        count = connection.execute(f"SELECT count(*) FROM {row[0]}").fetchone()[0]

    assert count == 1


def test_model_index__index_created__stores_binary_quantized_vector_of_each_chunk(tmp_path: Path) -> None:
    """Keep one bit for each dimension of a saved vector, 1 for a positive value, in the binary vector table."""
    spec = make_spec("bits", 8)
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(spec, create=True)
        values = (1.0, -1.0, 0.5, -0.5, 0.0, 2.0, -2.0, 3.0)
        chunk = EmbeddedChunk(digest="c1", text="text", embedding=Vector(model_id="bits", values=values))
        index.save_document(DocumentRecord(document_id="/a.txt", source="filesystem", title="a"), [chunk], {"c1"})
        vectors_table = _vectors_table(store, "bits")

        bits = store.connect().execute(f"SELECT embedding FROM binary_{vectors_table}").fetchall()

    assert bits == [(bytes([0b10100101]),)]


def test_model_index__chunk_deleted__deletes_its_binary_vector(tmp_path: Path) -> None:
    """Delete the binary vector of a chunk together with the chunk."""
    spec = make_spec("bits", 8)
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(spec, create=True)
        chunk = EmbeddedChunk(digest="c1", text="text", embedding=Vector(model_id="bits", values=(1.0,) * 8))
        index.save_document(DocumentRecord(document_id="/a.txt", source="filesystem", title="a"), [chunk], {"c1"})
        index.delete_documents(["/a.txt"])
        vectors_table = _vectors_table(store, "bits")

        count = store.connect().execute(f"SELECT count(*) FROM binary_{vectors_table}").fetchone()[0]

    assert count == 0


def test_model_index__legacy_index_opened_for_writing__fills_binary_vectors_without_rebuilding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fill a new binary vector table from the stored vectors, and keep the vector table as it is."""
    database_path = tmp_path / "ostra.db"
    build_legacy_database(database_path, tmp_path, monkeypatch)

    with SqliteChunkStore.open(database_path) as store:
        store.model_index(MXBAI_EMBED_LARGE, create=True)
        connection = store.connect()
        vectors = connection.execute("SELECT count(*) FROM chunk_vectors").fetchone()[0]
        bits = connection.execute("SELECT length(embedding) FROM binary_chunk_vectors").fetchall()

    assert vectors == 1
    assert bits == [(128,)]


def test_model_index__dimensions_not_multiple_of_8__creates_no_binary_vector_table(tmp_path: Path) -> None:
    """Skip the binary vector table for a model whose dimensions do not fill whole bytes."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        store.model_index(make_spec("small", 3), create=True)
        vectors_table = _vectors_table(store, "small")

        row = (
            store.connect()
            .execute("SELECT 1 FROM sqlite_master WHERE name = ?", (f"binary_{vectors_table}",))
            .fetchone()
        )

    assert row is None


def _vectors_table(store: SqliteChunkStore, model_id: str) -> str:
    """Return the name of the vector table of a model from the registry."""
    return (
        store.connect().execute("SELECT vectors_table FROM model_indexes WHERE model_id = ?", (model_id,)).fetchone()[0]
    )
