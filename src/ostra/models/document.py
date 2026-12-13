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
