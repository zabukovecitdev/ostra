from dataclasses import dataclass
from typing import TYPE_CHECKING

from ostra.types.embedding import Vector

if TYPE_CHECKING:
    from ostra.storage.base import ModelIndex
    from ostra.types.embedding import EmbeddingModel


@dataclass(frozen=True)
class DocumentRecord:
    """Hold what the store keeps about a document, apart from its chunks.

    Attributes:
        document_id: The ID of the document within its source.
        source: The name of the source that offered the document.
        title: The title of the document.
    """

    document_id: str
    source: str
    title: str


@dataclass(frozen=True)
class EmbeddedChunk:
    """Hold a chunk with its digest, its embedding vector and its MinHash signature.

    The signature is None when near-duplicate detection is off.

    Attributes:
        digest: The SHA-256 digest of the chunk text.
        text: The text of the chunk.
        embedding: The embedding vector of the chunk.
        signature: The serialized MinHash signature of the chunk, or None when near-duplicate detection is off.
    """

    digest: str
    text: str
    embedding: Vector
    signature: bytes | None = None


@dataclass(frozen=True)
class SignatureRecord:
    """Hold the MinHash signature of one stored chunk.

    A chunk that was stored before near-duplicate detection existed has no signature. Then the record holds the
    text of the chunk, so that the signature can be computed.

    Attributes:
        document_id: The ID of the document of the chunk.
        digest: The SHA-256 digest of the chunk text.
        signature: The serialized MinHash signature, or None when the chunk was stored without one.
        text: The text of the chunk when it has no signature, otherwise None.
    """

    document_id: str
    digest: str
    signature: bytes | None
    text: str | None = None


@dataclass(frozen=True)
class ChunkMatch:
    """Hold one stored chunk returned by a vector search.

    Attributes:
        document_id: The ID of the document that the chunk belongs to.
        source: The name of the source that offered the document.
        title: The title of the document.
        digest: The SHA-256 digest of the chunk text.
        text: The text of the chunk.
        distance: The cosine distance between the query and the chunk, where 0 means the same direction.
    """

    document_id: str
    source: str
    title: str
    digest: str
    text: str
    distance: float


@dataclass(frozen=True)
class ModelIndexStatistics:
    """Hold the size of the index of one embedding model.

    Attributes:
        model_id: The embedding model of the index.
        files: The number of files with at least one stored chunk.
        chunks: The number of stored chunks.
        last_indexed: When the newest chunk was stored, in UTC as "YYYY-MM-DD HH:MM:SS", or None when the index is
            empty.
    """

    model_id: str
    files: int
    chunks: int
    last_indexed: str | None


@dataclass(frozen=True)
class IndexSession:
    """The embedding model and the index of its chunks, while the database is open.

    Attributes:
        embedding_model: The embedding model of the configured settings.
        model_index: The stored index of the chunks of that model.
    """

    embedding_model: EmbeddingModel
    model_index: ModelIndex
