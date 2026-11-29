from collections.abc import Iterator

from ostra.models.document import Document
from ostra.models.document_record import DocumentRecord
from ostra.providers.sources.document_source import DocumentSource
from ostra.providers.sources.selected_documents_source import SelectedDocumentsSource


class ThreeDocuments(DocumentSource):
    """Offer three documents and own all of them."""

    def stream_documents(self) -> Iterator[Document]:
        """Yield a, b and c."""
        return (Document("list", document_id, document_id, "text") for document_id in ("a", "b", "c"))

    def owns(self, document: DocumentRecord) -> bool:
        """Own every document."""
        return True


def test_stream_documents__two_selected__yields_only_them_in_source_order() -> None:
    """Offer the selected documents only, in the order of the source."""
    source = SelectedDocumentsSource(ThreeDocuments(), {"c", "a"})

    assert [document.document_id for document in source.stream_documents()] == ["a", "c"]


def test_owns__any_document__returns_false() -> None:
    """Own no document, so that a run of the selection never removes a document."""
    assert not SelectedDocumentsSource(ThreeDocuments(), {"a"}).owns(DocumentRecord("b", "list", "b"))
