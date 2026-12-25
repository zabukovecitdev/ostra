from pathlib import Path
from types import TracebackType
from typing import Self

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Column
from rich.text import Text

from ostra.documents.document_source import DocumentSource
from ostra.indexing.processed_document import ProcessedDocument

DONE_MARK = "✓"
"""The mark before a file whose chunks changed in the run."""


class ProgressReporter:
    """Show the indexing progress on the terminal: a line for each changed file and a live line for the current one.

    Each file whose chunks changed gets a line with a check mark when it is done. The files that did not change are
    only counted, so that a run over an indexed folder prints nothing but the summary. The live line at the bottom
    shows a spinner, the current file, a bar, the count and the elapsed time. It is shown only in a terminal; the
    lines of the files are always printed.
    """

    def __init__(
        self, sources: list[DocumentSource], disable: bool | None = None, console: Console | None = None
    ) -> None:
        """Start the live line with the total count of documents, when every source knows it.

        Args:
            sources: The sources that will be indexed.
            disable: Hide the live line when True, show it when False. None hides it when the output is not a terminal.
            console: The console to write to. None writes to stdout.
        """
        self._console = console or Console(highlight=False)
        hidden = not self._console.is_terminal if disable is None else disable
        self._progress = _build_progress(self._console, hidden)
        self._task = self._progress.add_task("", total=_total_documents(sources), document="")
        self._progress.start()
        self._changed_document_ids: set[str] = set()
        self.processed_document_ids: set[str] = set()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Remove the live line."""
        self._progress.stop()

    def document_started(self, document_id: str) -> None:
        """Show the ID of the document that is being processed on the live line.

        Args:
            document_id: The ID of the document.
        """
        self._progress.update(self._task, document=display_name(document_id))

    def document_processed(self, document: ProcessedDocument) -> None:
        """Count one processed document, and print it when it changed.

        Args:
            document: The processed document and what it changed.
        """
        self.processed_document_ids.add(document.document_id)
        self._progress.advance(self._task)
        if document.changed:
            self._changed_document_ids.add(document.document_id)
            line = Text.assemble((DONE_MARK, "green"), " ", display_name(document.document_id))
            self._console.print(line, soft_wrap=True)

    def summary(self) -> str:
        """Return the count of the changed files and of the unchanged files.

        Returns:
            One line for the end of the run, which leaves out the unchanged files when there are none.
        """
        changed = len(self._changed_document_ids)
        unchanged = len(self.processed_document_ids - self._changed_document_ids)
        if not changed:
            return f"Nothing to index: {_count(unchanged, 'file')} up to date."

        indexed = f"Indexed {_count(changed, 'file')}"
        return f"{indexed}, {unchanged:,} unchanged." if unchanged else f"{indexed}."


def display_name(document_id: str) -> str:
    """Shorten the ID of a file in the current folder to its path from there, so that the file name stays visible.

    Args:
        document_id: The ID of a document, which is the absolute path of a file for the folders.

    Returns:
        The relative path when the file is in the current folder, otherwise the ID unchanged.
    """
    path = Path(document_id)
    if not path.is_absolute() or not path.is_relative_to(Path.cwd()):
        return document_id

    return str(path.relative_to(Path.cwd()))


def _build_progress(console: Console, disable: bool) -> Progress:
    """Build the live line: a spinner, the current file, a bar, the count and the elapsed time.

    The file name takes the free width and ends with an ellipsis when it is too long. The line disappears when the
    run ends, so that the summary follows the last changed file.
    """
    return Progress(
        SpinnerColumn(finished_text=DONE_MARK),
        TextColumn("{task.fields[document]}", markup=False, table_column=Column(ratio=1, no_wrap=True)),
        BarColumn(bar_width=30),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        disable=disable,
        transient=True,
        expand=True,
    )


def _count(number: int, noun: str) -> str:
    """Write a count with its noun, plural when the count is not 1."""
    return f"{number:,} {noun}" if number == 1 else f"{number:,} {noun}s"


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
