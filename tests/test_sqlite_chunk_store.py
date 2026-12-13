import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
import sqlite_vec
from conftest import make_spec

from ostra.errors.model_index_mismatch_error import ModelIndexMismatchError
from ostra.models.document_record import DocumentRecord
from ostra.models.embedded_chunk import EmbeddedChunk
from ostra.models.vector import Vector
from ostra.repositories.sqlite.sqlite_chunk_store import SqliteChunkStore
from ostra.repositories.sqlite.sqlite_model_index import SqliteModelIndex


def save_chunk(index: SqliteModelIndex, vector: Vector, digest: str = "c1") -> None:
    """Save one chunk with the vector in a document of its own digest."""
    chunk = EmbeddedChunk(digest=digest, text="text", embedding=vector)
    index.save_document(
        DocumentRecord(document_id=f"/{digest}.txt", source="filesystem", title=digest), [chunk], {digest}
    )


def test_model_index__two_models__each_gets_its_own_database_file(tmp_path: Path) -> None:
    """Create one database file for each model, named after the configured file and the model."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        store.model_index(make_spec("first", 8), create=True)
        store.model_index(make_spec("second", 4), create=True)

    assert sorted(path.name for path in tmp_path.iterdir() if path.suffix == ".db") == [
        "ostra-first.db",
        "ostra-second.db",
    ]
    assert _query(tmp_path / "ostra-first.db", "SELECT model_id, dimensions FROM index_metadata") == [("first", 8)]


def test_model_index__index_created__has_vectors_table_with_model_dimensions(tmp_path: Path) -> None:
    """Create a vectors table that has the dimensions of the model."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("small", 3), create=True)
        save_chunk(index, Vector(model_id="small", values=(1.0, 0.0, 0.0)))

    assert _query(tmp_path / "ostra-small.db", "SELECT vec_length(embedding) FROM vectors") == [(3,)]


def test_model_index__same_dimensions_other_fingerprint__raises_mismatch_error(tmp_path: Path) -> None:
    """Refuse to open the database of a model with other settings that make other vectors."""
    spec = make_spec("model", 4)
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        store.model_index(spec, create=True)
        with pytest.raises(ModelIndexMismatchError):
            store.model_index(replace(spec, provider_model="other:latest"), create=True)


def test_model_index__index_created__stores_binary_quantized_vector_of_each_chunk(tmp_path: Path) -> None:
    """Keep one bit for each dimension of a saved vector, 1 for a positive value, in the binary column."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        save_chunk(index, _bits_vector(1.0, -1.0, 0.5, -0.5, 0.0, 2.0, -2.0, 3.0))

    assert _query(tmp_path / "ostra-bits.db", "SELECT embedding_binary FROM vectors") == [(bytes([0b10100101]),)]


def test_model_index__binary_column__ranks_chunks_by_hamming_distance(tmp_path: Path) -> None:
    """Find the chunk whose signs match the query with a KNN query on the binary column."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        save_chunk(index, _bits_vector(*(1.0,) * 8), digest="positive")
        save_chunk(index, _bits_vector(*(-1.0,) * 8), digest="negative")

    rows = _query(
        tmp_path / "ostra-bits.db",
        "SELECT c.digest, v.distance FROM vectors v JOIN chunks c ON c.chunk_id = v.rowid "
        "WHERE v.embedding_binary MATCH vec_quantize_binary(vec_f32(?)) AND k = 2 ORDER BY v.distance",
        (sqlite_vec.serialize_float32([0.3] * 8),),
    )

    assert rows == [("positive", 0.0), ("negative", 8.0)]


def test_model_index__dimensions_not_multiple_of_8__creates_no_binary_column(tmp_path: Path) -> None:
    """Leave out the binary column for a model whose dimensions do not fill whole bytes, and still save vectors."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("small", 3), create=True)
        save_chunk(index, Vector(model_id="small", values=(1.0, 0.0, 0.0)))

    columns = _query(tmp_path / "ostra-small.db", "PRAGMA table_info(vectors)")

    assert [column[1] for column in columns] == ["rowid", "embedding"]


def test_save_document__title_changed__updates_every_chunk_of_the_document(tmp_path: Path) -> None:
    """Keep one title for a document, on its old chunks too, when a new chunk comes with a new title."""
    with SqliteChunkStore.open(tmp_path / "ostra.db") as store:
        index = store.model_index(make_spec("bits", 8), create=True)
        old = EmbeddedChunk(digest="old", text="old", embedding=_bits_vector(*(1.0,) * 8))
        new = EmbeddedChunk(digest="new", text="new", embedding=_bits_vector(*(-1.0,) * 8))
        index.save_document(DocumentRecord(document_id="/a.txt", source="filesystem", title="Old"), [old], {"old"})
        index.save_document(
            DocumentRecord(document_id="/a.txt", source="filesystem", title="New"), [new], {"old", "new"}
        )

    assert _query(tmp_path / "ostra-bits.db", "SELECT digest, title FROM chunks ORDER BY digest") == [
        ("new", "New"),
        ("old", "New"),
    ]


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


def _query(path: Path, sql: str, parameters: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
    """Run a query on a model database with the sqlite-vec functions, and return its rows."""
    with closing(sqlite3.connect(path)) as connection:
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        return connection.execute(sql, parameters).fetchall()


def _bits_vector(*values: float) -> Vector:
    """Return a vector of the 8-dimension test model "bits"."""
    return Vector(model_id="bits", values=values)
