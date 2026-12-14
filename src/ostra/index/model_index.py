from abc import ABC, abstractmethod
from collections.abc import Iterable, Set

from ostra.documents.document_record import DocumentRecord
from ostra.embedding.vector import Vector
from ostra.index.chunk_match import ChunkMatch
from ostra.indexing.embedded_chunk import EmbeddedChunk
from ostra.indexing.signature_record import SignatureRecord


class ChunkWriteIndex(ABC):
    """Define what the ingestion needs from the index of an embedding model."""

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
            new_chunks: The chunks to save, with their embeddings and their signatures.
            current_digests: The digests of all chunks that the document has now.
        """


class ChunkSearchIndex(ABC):
    """Define what the search needs from the index of an embedding model."""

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


class ChunkSignatureIndex(ABC):
    """Define what the near-duplicate detection needs from the index of an embedding model."""

    @abstractmethod
    def signature_records(self) -> list[SignatureRecord]:
        """Return the MinHash signature of each stored chunk.

        Returns:
            One record for each stored chunk. A chunk without a signature gives its text instead, when it has one.
        """

    @abstractmethod
    def save_signatures(self, records: Iterable[SignatureRecord]) -> None:
        """Store the signatures of stored chunks.

        Args:
            records: The records with the signatures to store. A record for a chunk that is not stored is ignored.
        """


class StoredDocumentIndex(ABC):
    """Define what the removal of missing documents needs from the index of an embedding model."""

    @abstractmethod
    def stored_documents(self) -> list[DocumentRecord]:
        """Return the documents that have at least one chunk in the index.

        Returns:
            The ID, source and title of each document, in document ID order.
        """

    @abstractmethod
    def delete_documents(self, document_ids: Iterable[str]) -> None:
        """Delete the chunks and vectors of documents from the index.

        Args:
            document_ids: The IDs of the documents to delete.
        """


class ModelIndex(ChunkSearchIndex, ChunkWriteIndex, ChunkSignatureIndex, StoredDocumentIndex):
    """Define the full index of one embedding model, which both searches and stores chunks."""
