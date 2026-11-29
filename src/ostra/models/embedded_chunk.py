from dataclasses import dataclass

from ostra.models.vector import Vector


@dataclass(frozen=True)
class EmbeddedChunk:
    """Hold a chunk with its digest, its embedding vector and its MinHash signature.

    The signature is None when near-duplicate detection is off.
    """

    digest: str
    text: str
    embedding: Vector
    signature: bytes | None = None
