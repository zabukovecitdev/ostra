from dataclasses import dataclass

from ostra.embedding.vector import Vector


@dataclass(frozen=True)
class EmbeddedChunk:
    """Hold a chunk with its digest and its embedding vector.

    Attributes:
        digest: The SHA-256 digest of the chunk text.
        text: The text of the chunk.
        embedding: The embedding vector of the chunk.
    """

    digest: str
    text: str
    embedding: Vector
