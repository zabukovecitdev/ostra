from collections.abc import Iterator

import pytest

from ostra.cli.progress import ProgressReporter, format_near_duplicate
from ostra.models.document import Document
from ostra.models.near_duplicate_chunk import NearDuplicateChunk
from ostra.providers.sources.document_source import DocumentSource


class CountedSource(DocumentSource):
    """Know how many documents it offers."""

    def stream_documents(self) -> Iterator[Document]:
        """Offer no documents."""
        return iter(())

    def count_documents(self) -> int | None:
        """Return three."""
        return 3


def near_duplicate(document_id: str, chunk_number: int, text: str = "alpha beta gamma") -> NearDuplicateChunk:
    """Build a skipped chunk of a document that matches notes/meeting.md."""
    return NearDuplicateChunk(
        document_id=document_id,
        chunk_number=chunk_number,
        text=text,
        matched_document_id="notes/meeting.md",
        similarity=0.914,
    )


class UncountedSource(DocumentSource):
    """Not know how many documents it offers."""

    def stream_documents(self) -> Iterator[Document]:
        """Offer no documents."""
        return iter(())


def test_progress_reporter__all_sources_count__total_is_the_sum() -> None:
    """Show a total when every source knows its count."""
    with ProgressReporter([CountedSource(), CountedSource()], disable=False) as progress:
        assert progress._bar.total == 6


def test_progress_reporter__a_source_cannot_count__total_is_unknown() -> None:
    """Show no total when one source cannot count."""
    with ProgressReporter([CountedSource(), UncountedSource()], disable=False) as progress:
        assert progress._bar.total is None


def test_progress_reporter__documents_processed__advances_the_bar() -> None:
    """Advance by one for each processed document."""
    with ProgressReporter([CountedSource()], disable=False) as progress:
        progress.document_started("a.txt")
        progress.document_processed("a.txt")

        assert progress._bar.n == 1


def test_near_duplicate_detected__two_chunks_of_one_document__prints_document_once_then_each_chunk(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Print the document ID once, then one indented line for each skipped chunk."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.near_duplicate_detected(near_duplicate("notes/copy.md", 3))
        progress.near_duplicate_detected(near_duplicate("notes/copy.md", 4))

    assert capsys.readouterr().out.splitlines() == [
        "notes/copy.md",
        '  ~ chunk 3 matches notes/meeting.md (similarity 0.91): "alpha beta gamma"',
        '  ~ chunk 4 matches notes/meeting.md (similarity 0.91): "alpha beta gamma"',
    ]


def test_format_near_duplicate__long_text__shortens_the_preview() -> None:
    """Show only the start of a long chunk, on one line."""
    line = format_near_duplicate(near_duplicate("a.txt", 1, text="word\n" * 40))

    assert line.endswith(f'"{("word " * 12).strip()}..."')


def test_near_duplicate_summary__chunks_in_two_documents__counts_chunks_and_documents() -> None:
    """Count the skipped chunks and the documents that they belong to."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        for document_id, chunk_number in [("a.txt", 1), ("a.txt", 2), ("b.txt", 1)]:
            progress.near_duplicate_detected(near_duplicate(document_id, chunk_number))

        assert progress.near_duplicate_summary() == "Skipped 3 near-duplicate chunks in 2 documents."


def test_near_duplicate_summary__one_chunk__uses_singular() -> None:
    """Write one chunk and one document without a plural."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.near_duplicate_detected(near_duplicate("a.txt", 1))

        assert progress.near_duplicate_summary() == "Skipped 1 near-duplicate chunk in 1 document."


def test_near_duplicate_summary__nothing_skipped__says_none_found() -> None:
    """Say that no near-duplicate was found."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        assert progress.near_duplicate_summary() == "No near-duplicate chunks found."


def test_documents_matching__chunks_of_two_documents__returns_those_that_matched_the_given_ones() -> None:
    """Name the documents whose skipped chunks matched one of the given documents."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.near_duplicate_detected(near_duplicate("a.txt", 1))
        progress.near_duplicate_detected(
            NearDuplicateChunk("b.txt", 1, "text", matched_document_id="other.md", similarity=0.9)
        )

        assert progress.documents_matching({"notes/meeting.md"}) == {"a.txt"}


def test_forget_near_duplicates__one_document__stops_counting_its_chunks() -> None:
    """Stop counting the skipped chunks of a document that is processed again."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.near_duplicate_detected(near_duplicate("a.txt", 1))
        progress.near_duplicate_detected(near_duplicate("b.txt", 1))

        progress.forget_near_duplicates({"a.txt"})

        assert progress.near_duplicate_summary() == "Skipped 1 near-duplicate chunk in 1 document."
