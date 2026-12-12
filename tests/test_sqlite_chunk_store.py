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
from ostra.repositories.sqlite.sqlite_model_index import SqliteModelIndex


def save_chunk(index: SqliteModelIndex, vector: Vector, digest: str = "c1") -> None:
    """Save one chunk with the vector in a document of its own digest."""
    chunk = EmbeddedChunk(digest=digest, text="text", embedding=vector)
    index.save_document(
        DocumentRecord(document_id=f"/{digest}.txt", source="filesystem", title=digest), [chunk], {digest}
    )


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
    """Keep one bit for each dimension of a saved vector, 1 for a positive value, in the binary column."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        values = (1.0, -1.0, 0.5, -0.5, 0.0, 2.0, -2.0, 3.0)
        save_chunk(index, Vector(model_id="bits", values=values))

        bits = store.connect().execute(f"SELECT embedding_binary FROM {_vectors_table(store, 'bits')}").fetchall()

    assert bits == [(bytes([0b10100101]),)]


def test_model_index__binary_column__ranks_chunks_by_hamming_distance(tmp_path: Path) -> None:
    """Find the chunk whose signs match the query with a KNN query on the binary column."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        save_chunk(index, Vector(model_id="bits", values=(1.0,) * 8), digest="positive")
        save_chunk(index, Vector(model_id="bits", values=(-1.0,) * 8), digest="negative")
        chunks_table, table = _tables(store, "bits")

        rows = (
            store.connect()
            .execute(
                f"SELECT c.digest, v.distance FROM {table} v JOIN {chunks_table} c ON c.chunk_id = v.rowid "
                "WHERE v.embedding_binary MATCH vec_quantize_binary(vec_f32(?)) AND k = 2 ORDER BY v.distance",
                (sqlite_vec.serialize_float32([0.3] * 8),),
            )
            .fetchall()
        )

    assert rows == [("positive", 0.0), ("negative", 8.0)]


def test_model_index__legacy_index_opened_for_writing__rebuilds_vector_table_with_binary_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuild the vector table from an earlier version with the binary column, and keep its vectors."""
    database_path = tmp_path / "ostra.db"
    build_legacy_database(database_path, tmp_path, monkeypatch)

    with SqliteChunkStore.open(database_path) as store:
        index = store.model_index(MXBAI_EMBED_LARGE, create=True)
        rows = store.connect().execute("SELECT rowid, length(embedding_binary) FROM chunk_vectors").fetchall()
        matches = index.search(Vector(model_id=MXBAI_EMBED_LARGE.model_id, values=(1.0,) + (0.0,) * 1023), limit=1)

    assert [length for _, length in rows] == [128]
    assert [match.digest for match in matches] == ["c1"]


def test_model_index__dimensions_not_multiple_of_8__creates_no_binary_column(tmp_path: Path) -> None:
    """Leave out the binary column for a model whose dimensions do not fill whole bytes, and still save vectors."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("small", 3), create=True)
        save_chunk(index, Vector(model_id="small", values=(1.0, 0.0, 0.0)))
        table = _vectors_table(store, "small")

        columns = [row[1] for row in store.connect().execute(f"PRAGMA table_info({table})")]

    assert columns == ["rowid", "embedding"]


def test_search__binary_search__reranks_candidates_by_cosine_distance(tmp_path: Path) -> None:
    """Return the candidates of the binary search nearest first, with the cosine distance of the full vectors."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        save_chunk(index, _bits_vector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), digest="same")
        save_chunk(index, _bits_vector(1.0, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1), digest="close")
        save_chunk(index, _bits_vector(-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0), digest="opposite")
        query = _bits_vector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

        binary = index.search(query, limit=3)
        full = index.search(query, limit=3, binary_search=False)

    assert [match.digest for match in binary] == ["same", "close", "opposite"]
    assert [match.distance for match in binary] == pytest.approx([match.distance for match in full])


def test_search__binary_search__returns_only_the_candidates_of_the_binary_column(tmp_path: Path) -> None:
    """Miss a chunk that is close by the full vector but outside the 20 binary candidates, unless the flag is off."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        for number in range(20):
            save_chunk(
                index, _bits_vector(0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 + number / 100), f"same-signs-{number}"
            )

        save_chunk(index, _bits_vector(10.0, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1), digest="other-signs")
        query = _bits_vector(10.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)

        binary = index.search(query, limit=1)
        full = index.search(query, limit=1, binary_search=False)

    assert binary[0].digest.startswith("same-signs-")
    assert full[0].digest == "other-signs"


def test_search__limit_above_candidates__returns_limit_chunks(tmp_path: Path) -> None:
    """Take as many binary candidates as the limit when it is above 20."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        for number in range(25):
            save_chunk(index, _bits_vector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 + number / 100), f"chunk-{number}")

        matches = index.search(_bits_vector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), limit=25)

    assert len(matches) == 25


def _vectors_table(store: SqliteChunkStore, model_id: str) -> str:
    """Return the name of the vector table of a model from the registry."""
    return (
        store.connect().execute("SELECT vectors_table FROM model_indexes WHERE model_id = ?", (model_id,)).fetchone()[0]
    )


def _tables(store: SqliteChunkStore, model_id: str) -> tuple[str, str]:
    """Return the names of the chunk table and the vector table of a model from the registry."""
    return (
        store.connect()
        .execute("SELECT chunks_table, vectors_table FROM model_indexes WHERE model_id = ?", (model_id,))
        .fetchone()
    )


def _bits_vector(*values: float) -> Vector:
    """Return a vector of the 8-dimension test model "bits"."""
    return Vector(model_id="bits", values=values)
