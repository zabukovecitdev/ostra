from dataclasses import dataclass


@dataclass(frozen=True)
class NearDuplicateChunk:
    """Describe a new chunk that is skipped, because it is almost the same as a stored chunk of another document.

    `chunk_number` is the 1-based position of the chunk in its document. `similarity` is the estimated Jaccard
    similarity of the 3-word shingles of the two chunks, from 0 to 1.
    """

    document_id: str
    chunk_number: int
    text: str
    matched_document_id: str
    similarity: float
