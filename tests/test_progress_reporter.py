import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from rich.console import Console

from ostra.cli.progress import ProgressReporter, display_name, format_near_duplicate
from ostra.models.document import Document
from ostra.models.near_duplicate_chunk import NearDuplicateChunk
from ostra.models.processed_document import ProcessedDocument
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
    with ProgressReporter([CountedSource(), CountedSource()], disable=True) as progress:
        assert progress._progress.tasks[0].total == 6


def test_progress_reporter__a_source_cannot_count__total_is_unknown() -> None:
    """Show no total when one source cannot count."""
    with ProgressReporter([CountedSource(), UncountedSource()], disable=True) as progress:
        assert progress._progress.tasks[0].total is None


def test_progress_reporter__documents_processed__advances_the_bar() -> None:
    """Advance by one for each processed document, changed or not."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.document_started("a.txt")
        progress.document_processed(ProcessedDocument("a.txt", embedded_chunks=2))
        progress.document_processed(ProcessedDocument("b.txt"))

        assert progress._progress.tasks[0].completed == 2


def test_progress_reporter__document_started__shows_it_on_the_live_line() -> None:
    """Show the ID of the current document on the live line, in a terminal."""
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, width=100)
    with ProgressReporter([CountedSource()], console=console) as progress:
        progress.document_started("notes/plan.md")
        progress._progress.refresh()

    assert "notes/plan.md" in output.getvalue()


def test_document_processed__changed_and_unchanged__prints_only_the_changed_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Print a check mark line for a document whose chunks changed, and nothing for an unchanged one."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.document_processed(ProcessedDocument("a.txt", embedded_chunks=1))
        progress.document_processed(ProcessedDocument("b.txt"))
        progress.document_processed(ProcessedDocument("c.txt", removed_chunks=1))

    assert capsys.readouterr().out.splitlines() == ["✓ a.txt", "✓ c.txt"]


def test_near_duplicate_detected__two_chunks_of_one_document__prints_them_under_the_document(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Print the document when it is done, then one indented line for each skipped chunk."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.near_duplicate_detected(near_duplicate("notes/copy.md", 3))
        progress.near_duplicate_detected(near_duplicate("notes/copy.md", 4))
        progress.document_processed(ProcessedDocument("notes/copy.md", embedded_chunks=1, near_duplicate_chunks=2))

    assert capsys.readouterr().out.splitlines() == [
        "✓ notes/copy.md",
        '  ~ chunk 3 matches notes/meeting.md (similarity 0.91): "alpha beta gamma"',
        '  ~ chunk 4 matches notes/meeting.md (similarity 0.91): "alpha beta gamma"',
    ]


def test_document_processed__only_near_duplicates__marks_it_and_counts_it_unchanged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mark a document that stored nothing because each new chunk was a near-duplicate, and not count it indexed."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.near_duplicate_detected(near_duplicate("notes/copy.md", 1))
        progress.document_processed(ProcessedDocument("notes/copy.md", near_duplicate_chunks=1))

        assert progress.summary() == "Nothing to index: 1 file up to date."
    assert capsys.readouterr().out.splitlines()[0] == "≈ notes/copy.md"


def test_document_processed__name_with_brackets__prints_it_as_it_is(capsys: pytest.CaptureFixture[str]) -> None:
    """Print a file name that looks like Rich markup without changing it."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.document_processed(ProcessedDocument("notes/[draft] plan.md", embedded_chunks=1))

    assert capsys.readouterr().out == "✓ notes/[draft] plan.md\n"


def test_display_name__file_in_current_folder__returns_its_relative_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Show a file in the current folder by its path from there."""
    monkeypatch.chdir(tmp_path)

    assert display_name(str(tmp_path / "notes" / "plan.md")) == str(Path("notes") / "plan.md")


def test_display_name__file_elsewhere_or_not_a_path__returns_the_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep the ID of a file outside the current folder, and an ID that is not a path."""
    monkeypatch.chdir(tmp_path / "..")
    outside = str(tmp_path.parent.parent / "other.md")

    assert [display_name(outside), display_name("note://1")] == [outside, "note://1"]


def test_format_near_duplicate__long_text__shortens_the_preview() -> None:
    """Show only the start of a long chunk, on one line."""
    line = format_near_duplicate(near_duplicate("a.txt", 1, text="word\n" * 40))

    assert line.endswith(f'"{("word " * 12).strip()}..."')


def test_summary__changed_and_unchanged__counts_both() -> None:
    """Count the changed files and the unchanged files."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.document_processed(ProcessedDocument("a.txt", embedded_chunks=1))
        progress.document_processed(ProcessedDocument("b.txt"))
        progress.document_processed(ProcessedDocument("c.txt"))

        assert progress.summary() == "Indexed 1 file, 2 unchanged."


def test_summary__nothing_changed__says_up_to_date() -> None:
    """Say that every file is up to date when no file changed."""
    with ProgressReporter([CountedSource()], disable=True) as progress:
        progress.document_processed(ProcessedDocument("a.txt"))

        assert progress.summary() == "Nothing to index: 1 file up to date."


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
