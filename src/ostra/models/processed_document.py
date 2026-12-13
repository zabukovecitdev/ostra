from dataclasses import dataclass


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
