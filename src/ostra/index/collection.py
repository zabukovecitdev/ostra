from abc import ABC, abstractmethod
from collections.abc import Iterable, Set

from ostra.documents.document_record import DocumentRecord
from ostra.embedding.vector import Vector
from ostra.index.chunk_match import ChunkMatch
from ostra.indexing.embedded_chunk import EmbeddedChunk


class WritableCollection(ABC):
    """Define what the ingestion needs from the collection of an embedding model."""

    @abstractmethod
    def stored_digests(self, document_id: str) -> set[str]:
        """Return the digests of the chunks that are stored for a document.

        Args:
            document_id: The ID of the document.

        Returns:
            The SHA-256 hex digests of the stored chunks.
        """

    @abstractmethod
    def save_document(
        self, document: DocumentRecord, new_chunks: Iterable[EmbeddedChunk], current_digests: Set[str]
    ) -> None:
        """Save a document and its new chunks, then delete the chunks that the document no longer has.

        Args:
            document: The ID, source and title of the document.
            new_chunks: The chunks to save, with their embeddings.
            current_digests: The digests of all chunks that the document has now.
        """


class SearchableCollection(ABC):
    """Define what the search needs from the collection of an embedding model."""

    @abstractmethod
    def search(self, query: Vector, limit: int, binary_search: bool = True) -> list[ChunkMatch]:
        """Return the stored chunks that are closest to a query vector.

        Args:
            query: The embedding vector of the query.
            limit: The number of chunks to return.
            binary_search: Take the candidates by the binary quantized vectors first, then rerank them by the full
                vectors. False compares the query with every full vector.

        Returns:
            The closest chunks, nearest first. Each match has a cosine distance, where 0 means the same direction.
        """

    @abstractmethod
    def search_document(self, query: Vector, document_id: str, limit: int) -> list[ChunkMatch]:
        """Return the chunks of one document that are closest to a query vector.

        Args:
            query: The embedding vector of the query.
            document_id: The ID of the document.
            limit: The number of chunks to return.

        Returns:
            The closest chunks of the document, nearest first. The list is empty for a document that is not stored.
        """

    @abstractmethod
    def documents_by_digest(self, digests: Iterable[str]) -> dict[str, list[DocumentRecord]]:
        """Return every document that has a chunk with one of some digests.

        Args:
            digests: The SHA-256 hex digests of the chunk texts.

        Returns:
            The documents of each digest, in document ID order. A digest that is not stored is left out.
        """


class PrunableCollection(ABC):
    """Define what the removal of missing documents needs from the collection of an embedding model."""

    @abstractmethod
    def stored_documents(self) -> list[DocumentRecord]:
        """Return the documents that have at least one chunk in the collection.

        Returns:
            The ID, source and title of each document, in document ID order.
        """

    @abstractmethod
    def delete_documents(self, document_ids: Iterable[str]) -> None:
        """Delete the chunks and vectors of documents from the collection.

        Args:
            document_ids: The IDs of the documents to delete.
        """


class Collection(SearchableCollection, WritableCollection, PrunableCollection):
    """Define the full collection of one embedding model, which both searches and stores chunks."""
