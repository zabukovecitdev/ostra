from dataclasses import dataclass

from ostra.embedding.vector import Vector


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
