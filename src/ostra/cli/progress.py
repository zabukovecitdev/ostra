from types import TracebackType
from typing import Self

from tqdm import tqdm

from ostra.models.near_duplicate_chunk import NearDuplicateChunk
from ostra.providers.sources.document_source import DocumentSource

PREVIEW_CHARACTERS = 60


class ProgressReporter:
    """Show the indexing progress on the terminal, with the count of documents and the current document.

    tqdm hides the bar when the output is not a terminal. The bar writes to stderr. Each skipped near-duplicate
    chunk is printed to stdout above the bar, under the ID of its document.
    """

    def __init__(self, sources: list[DocumentSource], disable: bool | None = None):
        """Start the bar with the total count of documents, when every source knows it.

        Args:
            sources: The sources that will be indexed.
            disable: Hide the bar when True, show it when False. None hides it when the output is not a terminal.
        """
        self._bar = tqdm(total=_total_documents(sources), unit="doc", desc="Indexing", disable=disable)
        self._near_duplicate_documents: list[str] = []
        self.near_duplicate_chunks = 0
        self.processed_document_ids: set[str] = set()

    def document_started(self, document_id: str) -> None:
        """Show the ID of the document that is being processed after the bar.

        Args:
            document_id: The ID of the document.
        """
        self._bar.set_postfix_str(document_id, refresh=True)

    def document_processed(self, document_id: str) -> None:
        """Count one processed document on the bar, and remember its ID.

        Args:
            document_id: The ID of the processed document. Not shown, because the next document replaces it.
        """
        self.processed_document_ids.add(document_id)
        self._bar.update(1)

    def near_duplicate_detected(self, chunk: NearDuplicateChunk) -> None:
        """Print a skipped near-duplicate chunk, under the ID of its document, and count it.

        Args:
            chunk: The skipped chunk and the document that it matches.
        """
        if chunk.document_id not in self._near_duplicate_documents[-1:]:
            self._near_duplicate_documents.append(chunk.document_id)
            tqdm.write(chunk.document_id)

        tqdm.write(format_near_duplicate(chunk))
        self.near_duplicate_chunks += 1

    def near_duplicate_summary(self) -> str:
        """Return the count of the skipped near-duplicate chunks and of their documents.

        Returns:
            One line for the end of the run.
        """
        if not self.near_duplicate_chunks:
            return "No near-duplicate chunks found."

        documents = len(set(self._near_duplicate_documents))
        return (
            f"Skipped {_count(self.near_duplicate_chunks, 'near-duplicate chunk')} in {_count(documents, 'document')}."
        )

    def close(self) -> None:
        """Close the bar."""
        self._bar.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _total_documents(sources: list[DocumentSource]) -> int | None:
    """Add up the document counts of the sources, when every source knows its count.

    Args:
        sources: The sources that will be indexed.

    Returns:
        The total, or None when a source cannot know its count before it reads the documents.
    """
    counts = [source.count_documents() for source in sources]
    known = [count for count in counts if count is not None]
    return sum(known) if len(known) == len(counts) else None


def format_near_duplicate(chunk: NearDuplicateChunk) -> str:
    """Describe a skipped near-duplicate chunk on one line, with the start of its text.

    Args:
        chunk: The skipped chunk.

    Returns:
        The line, indented under the ID of its document.
    """
    preview = " ".join(chunk.text.split())
    if len(preview) > PREVIEW_CHARACTERS:
        preview = preview[:PREVIEW_CHARACTERS].rstrip() + "..."

    return (
        f"  ~ chunk {chunk.chunk_number} matches {chunk.matched_document_id} "
        f'(similarity {chunk.similarity:.2f}): "{preview}"'
    )


def _count(number: int, noun: str) -> str:
    """Write a count with its noun, plural when the count is not 1."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"
