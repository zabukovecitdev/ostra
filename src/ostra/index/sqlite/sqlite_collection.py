import json
import sqlite3
from collections.abc import Iterable, Set

from ostra.config.constants import BINARY_SEARCH_CANDIDATES
from ostra.documents.document_record import DocumentRecord
from ostra.embedding.vector import Vector
from ostra.index.chunk_match import ChunkMatch
from ostra.index.collection import Collection
from ostra.indexing.embedded_chunk import EmbeddedChunk

BINARY_EMBEDDING_COLUMN = "embedding_binary"
"""The bit column of the vectors table that keeps the binary quantized vector of each chunk."""

MatchRow = tuple[str, str, str, str, str, float]
"""A search result row: the document ID, source, title, digest, text and cosine distance of a chunk."""


class SqliteCollection(Collection):
    """Keep the chunks of one embedding model in the chunks table and the vec0 vectors table of its database.

    Each chunk row also holds the source and the title of its document, so a document has no row of its own and is
    gone when its last chunk is deleted. The vectors table uses the chunk ID as its row ID. When the
    dimensions are a multiple of 8, each vectors row also keeps the binary quantized vector of the chunk.
    """

    def __init__(self, connection: sqlite3.Connection, model_id: str, dimensions: int) -> None:
        self._connection = connection
        self._model_id = model_id
        self._dimensions = dimensions
        self._binary_column = has_binary_column(dimensions)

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
        query_values = _serialized(self._checked(query))
        if binary_search and self._binary_column:
            rows = self._binary_search_rows(query_values, limit)
        else:
            rows = self._full_search_rows(query_values, limit)

        return _to_matches(rows)

    def search_document(self, query: Vector, document_id: str, limit: int) -> list[ChunkMatch]:
        """Return the chunks of one document that are closest to a query vector.

        The query reads only the vectors of the document and compares each full vector, so the result is exact and
        needs no binary search, whatever the size of the index.

        Args:
            query: The embedding vector of the query.
            document_id: The ID of the document.
            limit: The number of chunks to return.

        Returns:
            The closest chunks of the document, nearest first. The list is empty for a document that is not stored.
        """
        rows = self._connection.execute(
            "SELECT c.document_id, c.source, c.title, c.digest, c.chunk_text, "
            "vec_distance_cosine(v.embedding, ?) AS distance "
            "FROM chunks c JOIN vectors v ON v.rowid = c.chunk_id "
            "WHERE c.document_id = ? ORDER BY distance LIMIT ?",
            (_serialized(self._checked(query)), document_id, limit),
        ).fetchall()
        return _to_matches(rows)

    def stored_digests(self, document_id: str) -> set[str]:
        """Return the digests of the chunks that are stored for a document.

        Args:
            document_id: The ID of the document.

        Returns:
            The SHA-256 hex digests of the stored chunks.
        """
        rows = self._connection.execute("SELECT digest FROM chunks WHERE document_id = ?", (document_id,)).fetchall()
        return {row[0] for row in rows}

    def save_document(
        self, document: DocumentRecord, new_chunks: Iterable[EmbeddedChunk], current_digests: Set[str]
    ) -> None:
        """Save the new chunks of a document, then delete the chunks that the document no longer has.

        The stored chunks of the document get its current source and title first. Commit after that and after each
        chunk. The text and the vector of a chunk are written in one transaction.

        Args:
            document: The ID, source and title of the document.
            new_chunks: The chunks to save, with their embeddings.
            current_digests: The digests of all chunks that the document has now.
        """
        self._connection.execute(
            "UPDATE chunks SET source = ?, title = ? WHERE document_id = ?",
            (document.source, document.title, document.document_id),
        )
        self._connection.commit()

        for chunk in new_chunks:
            self._save_chunk(document, chunk)

        self._delete_stale_chunks(document.document_id, current_digests)

    def documents_by_digest(self, digests: Iterable[str]) -> dict[str, list[DocumentRecord]]:
        """Return every document that has a chunk with one of some digests.

        Args:
            digests: The SHA-256 hex digests of the chunk texts.

        Returns:
            The documents of each digest, in document ID order. A digest that is not stored is left out.
        """
        rows = self._connection.execute(
            "SELECT digest, document_id, source, title FROM chunks "
            "WHERE digest IN (SELECT value FROM json_each(?)) ORDER BY document_id",
            (json.dumps(list(digests)),),
        ).fetchall()
        documents: dict[str, list[DocumentRecord]] = {}
        for digest, document_id, source, title in rows:
            documents.setdefault(digest, []).append(DocumentRecord(document_id, source, title))

        return documents

    def stored_documents(self) -> list[DocumentRecord]:
        """Return the documents that have at least one chunk in the index.

        Returns:
            The ID, source and title of each document, in document ID order.
        """
        rows = self._connection.execute(
            "SELECT document_id, source, title FROM chunks GROUP BY document_id ORDER BY document_id"
        ).fetchall()
        return [
            DocumentRecord(document_id=document_id, source=source, title=title) for document_id, source, title in rows
        ]

    def delete_documents(self, document_ids: Iterable[str]) -> None:
        """Delete the chunks and vectors of documents from the index, in one transaction.

        Args:
            document_ids: The IDs of the documents to delete.
        """
        for document_id in document_ids:
            self._connection.execute(
                "DELETE FROM vectors WHERE rowid IN (SELECT chunk_id FROM chunks WHERE document_id = ?)",
                (document_id,),
            )
            self._connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))

        self._connection.commit()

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

    def _binary_search_rows(self, query_values: bytes, limit: int) -> list[MatchRow]:
        """Take the candidates by the binary column and rerank them by the full vectors, in one query.

        The candidates CTE runs a KNN query on the binary column, which ranks by Hamming distance. It takes
        BINARY_SEARCH_CANDIDATES chunks, or `limit` when that is larger, so that the search can still return
        `limit` chunks. The outer query computes the cosine distance of each candidate's full vector to the query
        and keeps the closest.

        Args:
            query_values: The query vector, serialized as float32.
            limit: The number of chunks to return.

        Returns:
            The rows of the closest chunks, nearest first.
        """
        return self._connection.execute(
            "WITH candidates AS ("
            "SELECT rowid FROM vectors "
            f"WHERE {BINARY_EMBEDDING_COLUMN} MATCH vec_quantize_binary(vec_f32(:query)) AND k = :candidates) "
            "SELECT c.document_id, c.source, c.title, c.digest, c.chunk_text, "
            "vec_distance_cosine(v.embedding, :query) AS distance FROM candidates "
            "JOIN vectors v ON v.rowid = candidates.rowid "
            "JOIN chunks c ON c.chunk_id = candidates.rowid "
            "ORDER BY distance LIMIT :limit",
            {"query": query_values, "candidates": max(BINARY_SEARCH_CANDIDATES, limit), "limit": limit},
        ).fetchall()

    def _full_search_rows(self, query_values: bytes, limit: int) -> list[MatchRow]:
        """Compare the query with every full vector and return the closest chunks.

        Args:
            query_values: The query vector, serialized as float32.
            limit: The number of chunks to return.

        Returns:
            The rows of the closest chunks, nearest first.
        """
        return self._connection.execute(
            "SELECT c.document_id, c.source, c.title, c.digest, c.chunk_text, v.distance FROM vectors v "
            "JOIN chunks c ON c.chunk_id = v.rowid "
            "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
            (query_values, limit),
        ).fetchall()

    def _save_chunk(self, document: DocumentRecord, chunk: EmbeddedChunk) -> None:
        """Insert a chunk and its vector, or replace both when the digest is already stored.

        Args:
            document: The ID, source and title of the document.
            chunk: The chunk with its embedding.
        """
        embedding = _serialized(self._checked(chunk.embedding))
        connection = self._connection
        connection.execute(
            "INSERT INTO chunks (document_id, source, title, digest, chunk_text) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (document_id, digest) DO UPDATE SET processed_at = CURRENT_TIMESTAMP, "
            "source = excluded.source, title = excluded.title, chunk_text = excluded.chunk_text",
            (document.document_id, document.source, document.title, chunk.digest, chunk.text),
        )
        chunk_id = connection.execute(
            "SELECT chunk_id FROM chunks WHERE document_id = ? AND digest = ?", (document.document_id, chunk.digest)
        ).fetchone()[0]
        connection.execute("DELETE FROM vectors WHERE rowid = ?", (chunk_id,))
        self._insert_vector(chunk_id, embedding)
        connection.commit()

    def _insert_vector(self, chunk_id: int, embedding: bytes) -> None:
        """Insert the vector of a chunk into the vectors table, without committing.

        When the vectors table has a binary column, sqlite-vec also quantizes the vector into it, one bit for each
        dimension, 1 when the value is positive.

        Args:
            chunk_id: The chunk ID, used as the row ID.
            embedding: The vector, serialized as float32.
        """
        if not self._binary_column:
            self._connection.execute("INSERT INTO vectors (rowid, embedding) VALUES (?, ?)", (chunk_id, embedding))
            return

        self._connection.execute(
            f"INSERT INTO vectors (rowid, embedding, {BINARY_EMBEDDING_COLUMN}) "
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
            (chunk_id,)
            for chunk_id, digest in self._connection.execute(
                "SELECT chunk_id, digest FROM chunks WHERE document_id = ?", (document_id,)
            ).fetchall()
            if digest not in current_digests
        ]
        if not stale:
            return

        self._connection.executemany("DELETE FROM vectors WHERE rowid = ?", stale)
        self._connection.executemany("DELETE FROM chunks WHERE chunk_id = ?", stale)
        self._connection.commit()


def has_binary_column(dimensions: int) -> bool:
    """Tell whether the vectors table of a model has the binary column.

    sqlite-vec packs eight dimensions into a byte, so only dimensions that are a multiple of 8 get one.

    Args:
        dimensions: The dimensions of the model.

    Returns:
        True when the vectors table has the binary column.
    """
    return dimensions % 8 == 0


def _serialized(values: list[float]) -> bytes:
    """Return the values as float32 bytes for sqlite-vec, and import it only now, because it is slow to import."""
    import sqlite_vec

    return sqlite_vec.serialize_float32(values)


def _to_matches(rows: list[MatchRow]) -> list[ChunkMatch]:
    """Convert the rows of a search to chunk matches, in the same order."""
    return [
        ChunkMatch(document_id=document_id, source=source, title=title, digest=digest, text=text, distance=distance)
        for document_id, source, title, digest, text, distance in rows
    ]
