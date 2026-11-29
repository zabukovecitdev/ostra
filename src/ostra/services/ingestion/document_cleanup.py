from collections.abc import Set

from ostra.providers.sources.document_source import DocumentSource
from ostra.repositories.model_index import StoredDocumentIndex


def remove_missing_documents(
    model_index: StoredDocumentIndex, sources: list[DocumentSource], processed_document_ids: Set[str]
) -> list[str]:
    """Remove the stored documents that a source owns but did not offer in a complete run.

    Call it only after every source was read without an error. A document that no source owns stays.

    Args:
        model_index: The index of the embedding model that was indexed.
        sources: The sources of the run.
        processed_document_ids: The IDs of the documents that the run processed.

    Returns:
        The IDs of the removed documents, in document ID order.
    """
    missing = [
        document.document_id
        for document in model_index.stored_documents()
        if document.document_id not in processed_document_ids and any(source.owns(document) for source in sources)
    ]
    if missing:
        model_index.delete_documents(missing)

    return missing
