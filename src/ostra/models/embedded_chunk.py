from dataclasses import dataclass

from ostra.models.vector import Vector


@dataclass(frozen=True)
class EmbeddedChunk:
    """Hold a chunk with its digest, its embedding vector and its MinHash signature."""

    digest: str
    text: str
    embedding: Vector
    # None when near-duplicate detection is off.
    signature: bytes | None = None
