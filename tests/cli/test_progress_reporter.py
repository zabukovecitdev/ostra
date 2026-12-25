import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from rich.console import Console

from ostra.cli.progress import ProgressReporter, display_name
from ostra.documents.document import Document
from ostra.documents.document_source import DocumentSource
from ostra.indexing.processed_document import ProcessedDocument


class CountedSource(DocumentSource):
    """Know how many documents it offers."""

    def stream_documents(self) -> Iterator[Document]:
        """Offer no documents."""
        return iter(())

    def count_documents(self) -> int | None:
        """Return three."""
        return 3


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
