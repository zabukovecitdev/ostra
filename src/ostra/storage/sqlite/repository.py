import sqlite3
from collections.abc import Iterable, Set
from contextlib import closing
from pathlib import Path
from types import TracebackType
from typing import Self

import sqlite_vec

from ostra.embedding.types import EmbeddingModelSpec, Vector
from ostra.storage.base import ModelIndex
from ostra.storage.errors import ModelIndexMismatchError, ModelNotIndexedError
from ostra.storage.sqlite.client import SqliteClient, connect_read_only
from ostra.storage.sqlite.migrator import SqliteMigrator
from ostra.storage.sqlite.schema import (
    BINARY_EMBEDDING_COLUMN,
    add_binary_column,
    add_signature_column,
    checked_table_name,
    create_index_tables,
    has_binary_column,
)
from ostra.storage.types import ChunkMatch, DocumentRecord, EmbeddedChunk, ModelIndexStatistics, SignatureRecord

BINARY_SEARCH_CANDIDATES = 20
"""The chunks that the binary search takes by Hamming distance before it reranks them by the full vector."""

RegistryRow = tuple[int, int, str | None, str, str]
"""A row of model_indexes: the model index ID, the dimensions, the fingerprint and the two table names.

The fingerprint is None for an index that an earlier version created.
"""


class SqliteModelIndex(ModelIndex):
    """Keep the chunks of one embedding model in a chunk table and a vec0 vector table.

    The vector table uses the chunk ID of the chunk table as its row ID. The MinHash signature of a chunk is a
    column of the chunk table, so it is deleted together with the chunk. When the vector table has a binary column,
    each row also keeps the binary quantized vector of the chunk there.
    """

    def __init__(
        self,
        connection: sqlite3.Connection,
        model_id: str,
        dimensions: int,
        chunks_table: str,
        vectors_table: str,
        binary_column: bool = False,
    ) -> None:
        self._connection = connection
        self._model_id = model_id
        self._dimensions = dimensions
        self._chunks_table = chunks_table
        self._vectors_table = vectors_table
        self._binary_column = binary_column

    def search(self, query: Vector, limit: int, binary_search: bool = True) -> list[ChunkMatch]:
        """Return the stored chunks that are closest to a query vector.

        With the binary search, one query takes the closest candidates by the Hamming distance of the binary column,
        then reranks them by the cosine distance of the full vectors. An index without a binary column always
        compares the query with every full vector.

        Args:
            query: The embedding vector of the query.
            limit: The number of chunks to return.
            binary_search: Take the candidates by the binary column first. False compares the query with every full
                vector.

        Returns:
            The closest chunks, nearest first. Each match has a cosine distance, where 0 means the same direction.
        """
        query_values = sqlite_vec.serialize_float32(self._checked(query))
        if binary_search and self._binary_column:
            rows = self._binary_search_rows(query_values, limit)
        else:
            rows = self._full_search_rows(query_values, limit)

        return [
            ChunkMatch(document_id=document_id, source=source, title=title, digest=digest, text=text, distance=distance)
            for document_id, source, title, digest, text, distance in rows
        ]

    def stored_digests(self, document_id: str) -> set[str]:
        """Return the digests of the chunks that are stored for a document.

        Args:
            document_id: The ID of the document.

        Returns:
            The SHA-256 hex digests of the stored chunks.
        """
        rows = self._connection.execute(
            f"SELECT digest FROM {self._chunks_table} WHERE document_id = ?", (document_id,)
        ).fetchall()
        return {row[0] for row in rows}

    def save_document(
        self, document: DocumentRecord, new_chunks: Iterable[EmbeddedChunk], current_digests: Set[str]
    ) -> None:
        """Save a document and its new chunks, then delete the chunks that the document no longer has.

        Commit after the document row and after each chunk. The text and the vector of a chunk are written in one
        transaction.

        Args:
            document: The ID, source and title of the document.
            new_chunks: The chunks to save, with their embeddings.
            current_digests: The digests of all chunks that the document has now.
        """
        self._connection.execute(
            "INSERT INTO documents (document_id, source, title) VALUES (?, ?, ?) "
            "ON CONFLICT (document_id) DO UPDATE SET "
            "source = excluded.source, title = excluded.title, processed_at = CURRENT_TIMESTAMP",
            (document.document_id, document.source, document.title),
        )
        self._connection.commit()

        for chunk in new_chunks:
            self._save_chunk(document.document_id, chunk)

        self._delete_stale_chunks(document.document_id, current_digests)

    def signature_records(self) -> list[SignatureRecord]:
        """Return the MinHash signature of each stored chunk.

        Returns:
            One record for each stored chunk. A chunk without a signature gives its text instead, when it has one.
        """
        rows = self._connection.execute(
            "SELECT document_id, digest, signature, CASE WHEN signature IS NULL THEN chunk_text END "
            f"FROM {self._chunks_table} ORDER BY chunk_id"
        ).fetchall()
        return [
            SignatureRecord(document_id=document_id, digest=digest, signature=signature, text=text)
            for document_id, digest, signature, text in rows
        ]

    def save_signatures(self, records: Iterable[SignatureRecord]) -> None:
        """Store the signatures of stored chunks in one transaction.

        Args:
            records: The records with the signatures to store. A record for a chunk that is not stored is ignored.
        """
        self._connection.executemany(
            f"UPDATE {self._chunks_table} SET signature = ? WHERE document_id = ? AND digest = ?",
            [(record.signature, record.document_id, record.digest) for record in records],
        )
        self._connection.commit()

    def stored_documents(self) -> list[DocumentRecord]:
        """Return the documents that have at least one chunk in the index.

        A document without a row in the documents table gets its ID as its title and an empty source.

        Returns:
            The ID, source and title of each document, in document ID order.
        """
        rows = self._connection.execute(
            "SELECT c.document_id, COALESCE(d.source, ''), COALESCE(d.title, c.document_id) "
            f"FROM (SELECT DISTINCT document_id FROM {self._chunks_table}) c "
            "LEFT JOIN documents d ON d.document_id = c.document_id ORDER BY c.document_id"
        ).fetchall()
        return [
            DocumentRecord(document_id=document_id, source=source, title=title) for document_id, source, title in rows
        ]

    def delete_documents(self, document_ids: Iterable[str]) -> None:
        """Delete the chunks and vectors of documents from the index, in one transaction.

        The row of a document in the documents table is deleted too, when no index of another model has chunks
        of the document.

        Args:
            document_ids: The IDs of the documents to delete.
        """
        for document_id in document_ids:
            self._connection.execute(
                f"DELETE FROM {self._vectors_table} WHERE rowid IN "
                f"(SELECT chunk_id FROM {self._chunks_table} WHERE document_id = ?)",
                (document_id,),
            )
            self._connection.execute(f"DELETE FROM {self._chunks_table} WHERE document_id = ?", (document_id,))
            if not self._indexed_by_any_model(document_id):
                self._connection.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

        self._connection.commit()

    def _binary_search_rows(self, query_values: bytes, limit: int) -> list[tuple[str, str, str, str, str, float]]:
        """Take the candidates by the binary column and rerank them by the full vectors, in one query.

        The candidates CTE runs a KNN query on the binary column, which ranks by Hamming distance. It takes
        BINARY_SEARCH_CANDIDATES chunks, or `limit` when that is larger, so that the search can still return
        `limit` chunks. The outer query computes the cosine distance of each candidate's full vector to the query
        and keeps the closest.

        Args:
            query_values: The query vector, serialized as float32.
            limit: The number of chunks to return.

        Returns:
            The document ID, source, title, digest, text and cosine distance of each chunk, nearest first.
        """
        return self._connection.execute(
            "WITH candidates AS ("
            f"SELECT rowid FROM {self._vectors_table} "
            f"WHERE {BINARY_EMBEDDING_COLUMN} MATCH vec_quantize_binary(vec_f32(:query)) AND k = :candidates) "
            "SELECT c.document_id, COALESCE(d.source, ''), COALESCE(d.title, c.document_id), c.digest, "
            "c.chunk_text, vec_distance_cosine(v.embedding, :query) AS distance FROM candidates "
            f"JOIN {self._vectors_table} v ON v.rowid = candidates.rowid "
            f"JOIN {self._chunks_table} c ON c.chunk_id = candidates.rowid "
            "LEFT JOIN documents d ON d.document_id = c.document_id "
            "ORDER BY distance LIMIT :limit",
            {"query": query_values, "candidates": max(BINARY_SEARCH_CANDIDATES, limit), "limit": limit},
        ).fetchall()

    def _full_search_rows(self, query_values: bytes, limit: int) -> list[tuple[str, str, str, str, str, float]]:
        """Compare the query with every full vector and return the closest chunks.

        Args:
            query_values: The query vector, serialized as float32.
            limit: The number of chunks to return.

        Returns:
            The document ID, source, title, digest, text and cosine distance of each chunk, nearest first.
        """
        return self._connection.execute(
            "SELECT c.document_id, COALESCE(d.source, ''), COALESCE(d.title, c.document_id), c.digest, "
            f"c.chunk_text, v.distance FROM {self._vectors_table} v "
            f"JOIN {self._chunks_table} c ON c.chunk_id = v.rowid "
            "LEFT JOIN documents d ON d.document_id = c.document_id "
            "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
            (query_values, limit),
        ).fetchall()

    def _checked(self, vector: Vector) -> list[float]:
        """Check that a vector belongs to the model of this index and has its size.

        Args:
            vector: The vector to check.

        Returns:
            The values of the vector.

        Raises:
            ValueError: When the vector comes from another model or has the wrong size.
        """
        if vector.model_id != self._model_id or len(vector.values) != self._dimensions:
            raise ValueError(
                f"Vector does not fit the index. Index={self._model_id}/{self._dimensions} "
                f"Vector={vector.model_id}/{len(vector.values)}"
            )

        return list(vector.values)

    def _indexed_by_any_model(self, document_id: str) -> bool:
        """Check whether the index of any model has a chunk of a document.

        Args:
            document_id: The ID of the document.

        Returns:
            True when at least one chunk table has a chunk of the document.
        """
        chunk_tables = [row[0] for row in self._connection.execute("SELECT chunks_table FROM model_indexes")]
        return any(
            self._connection.execute(
                f"SELECT 1 FROM {checked_table_name(table)} WHERE document_id = ? LIMIT 1", (document_id,)
            ).fetchone()
            for table in chunk_tables
        )

    def _save_chunk(self, document_id: str, chunk: EmbeddedChunk) -> None:
        """Insert a chunk and its vector, or replace both when the digest is already stored.

        Args:
            document_id: The ID of the document.
            chunk: The chunk with its embedding.
        """
        embedding = sqlite_vec.serialize_float32(self._checked(chunk.embedding))
        connection = self._connection
        connection.execute(
            f"INSERT INTO {self._chunks_table} (document_id, digest, chunk_text, signature) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (document_id, digest) DO UPDATE SET "
            "processed_at = CURRENT_TIMESTAMP, chunk_text = excluded.chunk_text, signature = excluded.signature",
            (document_id, chunk.digest, chunk.text, chunk.signature),
        )
        chunk_id = connection.execute(
            f"SELECT chunk_id FROM {self._chunks_table} WHERE document_id = ? AND digest = ?",
            (document_id, chunk.digest),
        ).fetchone()[0]
        connection.execute(f"DELETE FROM {self._vectors_table} WHERE rowid = ?", (chunk_id,))
        self._insert_vector(chunk_id, embedding)
        connection.commit()

    def _insert_vector(self, chunk_id: int, embedding: bytes) -> None:
        """Insert the vector of a chunk into the vector table, without committing.

        When the vector table has a binary column, sqlite-vec also quantizes the vector into it, one bit for each
        dimension, 1 when the value is positive.

        Args:
            chunk_id: The chunk ID, used as the row ID.
            embedding: The vector, serialized as float32.
        """
        if not self._binary_column:
            self._connection.execute(
                f"INSERT INTO {self._vectors_table} (rowid, embedding) VALUES (?, ?)", (chunk_id, embedding)
            )
            return

        self._connection.execute(
            f"INSERT INTO {self._vectors_table} (rowid, embedding, {BINARY_EMBEDDING_COLUMN}) "
            "VALUES (?, ?, vec_quantize_binary(vec_f32(?)))",
            (chunk_id, embedding, embedding),
        )

    def _delete_stale_chunks(self, document_id: str, current_digests: Set[str]) -> None:
        """Delete the stored chunks and vectors of a document whose digest is not current.

        Args:
            document_id: The ID of the document.
            current_digests: The digests that the document has now.
        """
        stale = [
            (chunk_id, digest)
            for chunk_id, digest in self._connection.execute(
                f"SELECT chunk_id, digest FROM {self._chunks_table} WHERE document_id = ?", (document_id,)
            ).fetchall()
            if digest not in current_digests
        ]
        if not stale:
            return

        self._connection.executemany(f"DELETE FROM {self._vectors_table} WHERE rowid = ?", [(row[0],) for row in stale])
        self._connection.executemany(
            f"DELETE FROM {self._chunks_table} WHERE chunk_id = ?", [(row[0],) for row in stale]
        )
        self._connection.commit()


class SqliteChunkStore:
    """Keep the chunks of each embedding model in a local SQLite database with the sqlite-vec extension.

    The store opens the database through the client, applies the migrations, and finds, creates and opens the
    index of each model through the model_indexes registry table. Each index is a SqliteModelIndex.
    """

    def __init__(self, database: SqliteClient) -> None:
        self._database = database

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the connection of the database."""
        self._database.close()

    def model_index(self, spec: EmbeddingModelSpec, create: bool) -> SqliteModelIndex:
        """Return the index of an embedding model, and create it first when asked.

        A new index gets its own chunk table and its own vector table, sized for the model. Only a call with
        `create` set can change the schema. It also adds the signature column to a chunk table from an earlier
        version, and rebuilds a vector table from an earlier version with a binary column. The index of the first
        model has no fingerprint until a call with
        `create` set stores it.

        Args:
            spec: The embedding model.
            create: Create the index when it does not exist.

        Returns:
            The index of the model.

        Raises:
            ModelNotIndexedError: When the index does not exist and `create` is False.
            ModelIndexMismatchError: When the stored dimensions or fingerprint differ from the spec.
        """
        connection = self._database.connect()
        row = self._find_index(connection, spec.model_id)
        if row is None:
            if not create:
                raise ModelNotIndexedError(spec.model_id, self._indexed_model_ids(connection))

            row = self._create_index(connection, spec)

        _, stored_dimensions, stored_fingerprint, chunks_table, vectors_table = row
        if stored_dimensions != spec.dimensions or stored_fingerprint not in (None, spec.fingerprint):
            raise ModelIndexMismatchError(spec.model_id, stored_dimensions, spec.dimensions)

        if stored_fingerprint is None and create:
            connection.execute(
                "UPDATE model_indexes SET fingerprint = ? WHERE model_id = ?", (spec.fingerprint, spec.model_id)
            )
            connection.commit()

        if create:
            add_signature_column(connection, checked_table_name(chunks_table))
            add_binary_column(connection, checked_table_name(vectors_table), spec.dimensions)

        return SqliteModelIndex(
            connection,
            model_id=spec.model_id,
            dimensions=spec.dimensions,
            chunks_table=checked_table_name(chunks_table),
            vectors_table=checked_table_name(vectors_table),
            binary_column=has_binary_column(connection, checked_table_name(vectors_table)),
        )

    def connect(self) -> sqlite3.Connection:
        """Return the open connection of the database."""
        return self._database.connect()

    @classmethod
    def open(cls, path: Path) -> Self:
        """Create the database when it is missing, apply the migrations and return the store.

        Args:
            path: Location of the database file.

        Returns:
            A store that is ready for use.
        """
        database = SqliteClient(path)
        database.ensure_database()
        SqliteMigrator(database).migrate()
        return cls(database)

    def _find_index(self, connection: sqlite3.Connection, model_id: str) -> RegistryRow | None:
        """Read the registry row of a model.

        Args:
            connection: An open connection.
            model_id: The ID of the model.

        Returns:
            The model index ID, the dimensions, the fingerprint and the two table names. None when the model has
            no index.
        """
        return connection.execute(
            "SELECT model_index_id, dimensions, fingerprint, chunks_table, vectors_table "
            "FROM model_indexes WHERE model_id = ?",
            (model_id,),
        ).fetchone()

    def _indexed_model_ids(self, connection: sqlite3.Connection) -> list[str]:
        """List the models that have an index with at least one chunk.

        Args:
            connection: An open connection.

        Returns:
            The model IDs in the order of their creation.
        """
        model_ids = []
        for model_id, chunks_table in connection.execute(
            "SELECT model_id, chunks_table FROM model_indexes ORDER BY model_index_id"
        ).fetchall():
            if connection.execute(f"SELECT 1 FROM {checked_table_name(chunks_table)} LIMIT 1").fetchone():
                model_ids.append(model_id)

        return model_ids

    def _create_index(self, connection: sqlite3.Connection, spec: EmbeddingModelSpec) -> RegistryRow:
        """Create the chunk table and the vector table of a model in one write transaction.

        The registry is read again after the write lock is held, so two processes cannot create the same index.

        Args:
            connection: An open connection.
            spec: The embedding model.

        Returns:
            The registry row of the index.
        """
        connection.execute("BEGIN IMMEDIATE")
        try:
            row = self._find_index(connection, spec.model_id)
            if row is not None:
                connection.rollback()
                return row

            cursor = connection.execute(
                "INSERT INTO model_indexes (model_id, dimensions, fingerprint, chunks_table, vectors_table) "
                "VALUES (?, ?, ?, '', '')",
                (spec.model_id, spec.dimensions, spec.fingerprint),
            )
            model_index_id = int(cursor.lastrowid or 0)
            chunks_table = f"chunks_{model_index_id}"
            vectors_table = f"vectors_{model_index_id}"
            connection.execute(
                "UPDATE model_indexes SET chunks_table = ?, vectors_table = ? WHERE model_id = ?",
                (chunks_table, vectors_table, spec.model_id),
            )
            create_index_tables(connection, chunks_table, vectors_table, spec.dimensions)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

        return model_index_id, spec.dimensions, spec.fingerprint, chunks_table, vectors_table


def read_index_statistics(database_path: Path) -> list[ModelIndexStatistics]:
    """Count the files and chunks of the index of each embedding model, without changing the database.

    The database is opened read-only, so that reading the statistics never creates or migrates it.

    Args:
        database_path: The SQLite database file. It must exist.

    Returns:
        The statistics of each model index, in the order the indexes were created.

    Raises:
        sqlite3.Error: When the database cannot be read, for example because an older version wrote it and
            ostra index has not updated it yet.
        ValueError: When the registry names a chunk table that is not a plain identifier.
    """
    with closing(connect_read_only(database_path)) as connection:
        rows = connection.execute("SELECT model_id, chunks_table FROM model_indexes ORDER BY model_index_id").fetchall()
        return [_model_index_statistics(connection, model_id, chunks_table) for model_id, chunks_table in rows]


def read_documents(database_path: Path, model_id: str) -> list[DocumentRecord]:
    """Return the documents with at least one chunk in the index of a model, without changing the database.

    A document without a row in the documents table gets its ID as its title and an empty source, as in the index.

    Args:
        database_path: The SQLite database file. It must exist.
        model_id: The embedding model of the index.

    Returns:
        The documents, whose IDs are the file paths for files. Empty when the model has no index.

    Raises:
        sqlite3.Error: When the database cannot be read.
        ValueError: When the registry names a chunk table that is not a plain identifier.
    """
    with closing(connect_read_only(database_path)) as connection:
        row = connection.execute("SELECT chunks_table FROM model_indexes WHERE model_id = ?", (model_id,)).fetchone()
        if row is None:
            return []

        table = checked_table_name(row[0])
        rows = connection.execute(
            f"SELECT c.document_id, COALESCE(d.source, ''), COALESCE(d.title, c.document_id) "
            f"FROM (SELECT DISTINCT document_id FROM {table}) c "
            "LEFT JOIN documents d ON d.document_id = c.document_id"
        ).fetchall()
        return [DocumentRecord(document_id=row[0], source=row[1], title=row[2]) for row in rows]


def _model_index_statistics(connection: sqlite3.Connection, model_id: str, chunks_table: str) -> ModelIndexStatistics:
    """Count the files and chunks in the chunk table of one model index.

    Args:
        connection: A read-only connection.
        model_id: The embedding model of the index.
        chunks_table: The chunk table of the index.

    Returns:
        The statistics of the index.
    """
    table = checked_table_name(chunks_table)
    files, chunks, last_indexed = connection.execute(
        f"SELECT COUNT(DISTINCT document_id), COUNT(*), MAX(processed_at) FROM {table}"
    ).fetchone()
    return ModelIndexStatistics(model_id=model_id, files=files, chunks=chunks, last_indexed=last_indexed)
