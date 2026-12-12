from dataclasses import dataclass


@dataclass(frozen=True)
class NearDuplicateChunk:
    """Describe a new chunk that is skipped, because it is almost the same as a stored chunk of another document.

    Attributes:
        document_id: The ID of the document of the skipped chunk.
        chunk_number: The 1-based position of the chunk in its document.
        text: The text of the skipped chunk.
        matched_document_id: The ID of the other document, whose stored chunk it matches.
        similarity: The estimated Jaccard similarity of the 3-word shingles of the two chunks, from 0 to 1.
    """

    document_id: str
    chunk_number: int
    text: str
    matched_document_id: str
    similarity: float
