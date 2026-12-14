from abc import ABC, abstractmethod
from collections.abc import Iterator

from ostra.documents.document import Document
from ostra.documents.document_record import DocumentRecord


class DocumentSource(ABC):
    """Define the interface that every source of documents implements."""

    @abstractmethod
    def stream_documents(self) -> Iterator[Document]:
        """Yield each document of the source, one at a time.

        A source must not use the database. It runs in its own thread.

        Yields:
            One document with its full text.
        """

    def owns(self, document: DocumentRecord) -> bool:
        """Decide whether the source is responsible for a stored document.

        After a complete run, a stored document that the source owns but did not offer is gone, and its chunks are
        removed. The default owns no document, so a source that does not override it never causes a removal.

        Args:
            document: The ID, source and title of a stored document.

        Returns:
            True when the source would have offered the document if it still existed.
        """
        return False

    def count_documents(self) -> int | None:
        """Return how many documents the source offers, so that a progress bar can show the total.

        Returns:
            The number of documents, or None when the source cannot know it before it reads them.
        """
        return None
