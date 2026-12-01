import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Footer, Label, ListItem, ListView, Static

from ostra.cli.result_opener import open_result
from ostra.cli.search_output import similarity
from ostra.models.chunk_match import ChunkMatch

MIN_HIGHLIGHT_LENGTH = 3
"""Query words shorter than this are not marked in the preview, so that words like "a" or "of" do not light up."""
OpenFile = Callable[[Path], str]
"""Opens a file and returns a line that tells what was opened."""


def display_path(document_id: str) -> str:
    """Shorten a path inside the home folder to start with ~."""
    path = Path(document_id)
    if not path.is_relative_to(Path.home()):
        return document_id

    return str(Path("~") / path.relative_to(Path.home()))


def browse_results(query: str, matches: list[ChunkMatch], open_file: OpenFile = open_result) -> None:
    """Show the chunks of a search in a full-screen list, and open the file of each chunk the user picks.

    Args:
        query: The text that was searched for. Its words are marked in the preview.
        matches: The chunks of the search, nearest first.
        open_file: Opens a file and returns a line that tells what was opened.
    """
    if not matches:
        print("No matching chunks.")
        return

    SearchBrowser(query, matches, open_file).run()


def query_words(query: str) -> list[str]:
    """Return the words of a query that the preview marks: those with at least MIN_HIGHLIGHT_LENGTH characters."""
    return [word for word in re.findall(r"\w+", query) if len(word) >= MIN_HIGHLIGHT_LENGTH]


class SearchBrowser(App[None]):
    """List the chunks of a search with their file and a one-line preview, and show the highlighted chunk below.

    Enter or a click opens the file of the chunk in its default application. The list stays open, so the user
    can open more files. q or Escape quits.
    """

    CSS = """
    #summary { padding: 0 1; background: $panel; }
    #results { height: 3fr; }
    #results > ListItem { padding: 0 1; }
    #results Label { width: 1fr; text-wrap: nowrap; text-overflow: ellipsis; }
    #preview { height: 2fr; border-top: solid $accent; padding: 0 1; }
    """
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("enter", "open", "Open file", priority=True),
        Binding("q", "quit", "Quit"),
        Binding("escape", "quit", "Quit", show=False),
    ]

    def __init__(self, query: str, matches: list[ChunkMatch], open_file: OpenFile) -> None:
        """Create the browser.

        Args:
            query: The text that was searched for.
            matches: The chunks of the search, nearest first. The list must not be empty.
            open_file: Opens a file and returns a line that tells what was opened.
        """
        super().__init__()
        self._query = query
        self._matches = matches
        self._open_file = open_file
        self._chunks_per_file = Counter(match.document_id for match in matches)

    def compose(self) -> ComposeResult:
        """Build the summary line, the result list, the preview and the key help."""
        yield Static(_summary(self._query, len(self._matches)), id="summary")
        yield ListView(*(_result_item(match) for match in self._matches), id="results")
        with VerticalScroll(id="preview"):
            yield Static(id="preview-text")
        yield Footer()

    def on_mount(self) -> None:
        """Show the nearest chunk in the preview."""
        self._show_preview(0)

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        """Show the highlighted chunk in the preview."""
        if event.list_view.index is not None:
            self._show_preview(event.list_view.index)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        """Open the file of a clicked chunk."""
        self.action_open()

    def action_open(self) -> None:
        """Open the file of the highlighted chunk and tell the user what was opened.

        The message is shown as plain text, because a path can hold square brackets that Textual reads as markup.
        """
        index = self.query_one("#results", ListView).index
        if index is None:
            return

        self.notify(self._open_file(Path(self._matches[index].document_id)), markup=False)

    def _show_preview(self, index: int) -> None:
        """Show the file, the similarity and the whole text of a chunk, with the query words marked.

        A query without marked words skips the marking, because an empty word list matches at every character.
        """
        match = self._matches[index]
        heading = Text(display_path(match.document_id), style="bold")
        heading.append(f"\n{_percent(match)} similar", style="dim")
        count = self._chunks_per_file[match.document_id]
        if count > 1:
            heading.append(f" · {count} of the results are from this file", style="dim")

        body = Text(match.text)
        words = query_words(self._query)
        if words:
            body.highlight_words(words, style="bold reverse", case_sensitive=False)
        self.query_one("#preview-text", Static).update(Text("\n\n").join([heading, body]))
        self.query_one("#preview", VerticalScroll).scroll_home(animate=False)


def _summary(query: str, count: int) -> Text:
    """Name the query and the number of chunks found."""
    noun = "chunk" if count == 1 else "chunks"
    return Text.assemble(f"{count} {noun} for ", (query, "bold"))


def _result_item(match: ChunkMatch) -> ListItem:
    """Show a chunk as its similarity and file on one line, and the start of its text on the next."""
    title = Text.assemble((f"{_percent(match):>4} ", "bold"), (display_path(match.document_id), "bold"))
    preview = Text(" ".join(match.text.split()), style="dim")
    return ListItem(Label(title), Label(preview))


def _percent(match: ChunkMatch) -> str:
    """Return the similarity of a chunk as a whole percentage."""
    return f"{round(similarity(match.distance) * 100)}%"
