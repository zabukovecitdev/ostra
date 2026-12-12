import sqlite3
from collections.abc import Iterable, Set

import sqlite_vec

from ostra.constants import BINARY_SEARCH_CANDIDATES
from ostra.models.chunk_match import ChunkMatch
from ostra.models.document_record import DocumentRecord
from ostra.models.embedded_chunk import EmbeddedChunk
from ostra.models.signature_record import SignatureRecord
from ostra.models.vector import Vector
from ostra.repositories.model_index import ModelIndex
from ostra.repositories.sqlite.table_name import checked_table_name

BINARY_EMBEDDING_COLUMN = "embedding_binary"
"""The bit column of a vector table that keeps the binary quantized vector of each chunk."""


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
