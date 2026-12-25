from dataclasses import dataclass

from ostra.documents.document_record import DocumentRecord


@dataclass(frozen=True)
class SearchResult:
    """Hold one chunk text found by a search, with every document that contains exactly this text.

    Attributes:
        documents: The documents with this chunk text, in document ID order. There is always at least one.
        digest: The SHA-256 digest of the chunk text.
        text: The text of the chunk.
        distance: The cosine distance between the query and the chunk, where 0 means the same direction.
    """

    documents: tuple[DocumentRecord, ...]
    digest: str
    text: str
    distance: float

    @property
    def document(self) -> DocumentRecord:
        """Return the first document, which stands for the result where only one fits."""
        return self.documents[0]

    @property
    def other_documents(self) -> tuple[DocumentRecord, ...]:
        """Return the documents after the first, which hold the same text."""
        return self.documents[1:]
