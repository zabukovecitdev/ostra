from dataclasses import dataclass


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
