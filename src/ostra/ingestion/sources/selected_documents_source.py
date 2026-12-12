from collections.abc import Iterator, Set

from ostra.ingestion.document import Document
from ostra.ingestion.sources.document_source import DocumentSource


class SelectedDocumentsSource(DocumentSource):
    """Offer only some documents of another source.

    It owns no document, so a run of it never causes a removal.
    """

    def __init__(self, source: DocumentSource, document_ids: Set[str]) -> None:
        """Select the documents.

        Args:
            source: The source that offers the documents.
            document_ids: The IDs of the documents to offer.
        """
        self._source = source
        self._document_ids = document_ids

    def stream_documents(self) -> Iterator[Document]:
        """Yield the selected documents of the source, in the order of the source.

        Yields:
            One selected document at a time.
        """
        return (document for document in self._source.stream_documents() if document.document_id in self._document_ids)
