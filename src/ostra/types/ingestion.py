from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """Hold one document that a source offers to the ingestion pipeline.

    The pipeline stores the chunks of a document under its `document_id`. It does not know where the
    document comes from.

    Attributes:
        source: The name of the source that offers the document, such as filesystem.
        document_id: The ID of the document within its source, such as the path of a file.
        title: The title of the document, such as the file name.
        text: The full text of the document.
    """

    source: str
    document_id: str
    title: str
    text: str


@dataclass(frozen=True)
class ProcessedDocument:
    """Describe what processing a document changed in the index.

    Attributes:
        document_id: The ID of the document.
        embedded_chunks: The number of chunks that were embedded and stored.
        removed_chunks: The number of stored chunks that the document no longer has, which were deleted.
        near_duplicate_chunks: The number of new chunks that were skipped as near-duplicates of another document.
    """

    document_id: str
    embedded_chunks: int = 0
    removed_chunks: int = 0
    near_duplicate_chunks: int = 0

    @property
    def changed(self) -> bool:
        """Return True when chunks of the document were stored or deleted. Skipped near-duplicates change nothing."""
        return self.embedded_chunks + self.removed_chunks > 0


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


@dataclass(frozen=True)
class SignatureMatch:
    """Name the stored chunk that a signature matches, and how similar the two chunks are.

    Attributes:
        document_id: The ID of the document of the matched chunk.
        digest: The digest of the matched chunk.
        similarity: The estimated Jaccard similarity of the two chunks, from 0 to 1.
    """

    document_id: str
    digest: str
    similarity: float
