from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentRecord:
    """Hold what the store keeps about a document, apart from its chunks.

    Attributes:
        document_id: The ID of the document within its source.
        source: The name of the source that offered the document.
        title: The title of the document.
    """

    document_id: str
    source: str
    title: str
