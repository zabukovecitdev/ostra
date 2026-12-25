import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from textual.pilot import Pilot
from textual.widgets import Label, ListView, Static

from ostra.cli.search_browser import SearchBrowser, browse_results, display_path, query_words
from ostra.documents.document_record import DocumentRecord
from ostra.search.search_result import SearchResult

Steps = Callable[[Pilot[None]], Awaitable[None]]
"""The key presses and checks of one test, run while the browser is open."""


class OpenRecorder:
    """Stand in for open_result and remember the opened paths."""

    def __init__(self) -> None:
        self.opened: list[Path] = []

    def __call__(self, path: Path) -> str:
        self.opened.append(path)
        return f"opened {path}"


def chunk(document_id: str, text: str, distance: float = 0.13, also_in: tuple[str, ...] = ()) -> SearchResult:
    """Build a search result of a file, and of the other files with the same text."""
    documents = tuple(DocumentRecord(path, source="filesystem", title=path) for path in (document_id, *also_in))
    return SearchResult(documents=documents, digest=text, text=text, distance=distance)


def run_browser(browser: SearchBrowser, steps: Steps) -> None:
    """Open the browser in a headless terminal, run the steps, and close it."""

    async def run() -> None:
        async with browser.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await steps(pilot)

    asyncio.run(run())


def preview_text(browser: SearchBrowser) -> str:
    """Return the plain text of the preview."""
    return str(browser.query_one("#preview-text", Static).render())


def test_browser__start__previews_nearest_chunk_with_its_file() -> None:
    """Show the file, the similarity and the whole text of the first chunk."""
    browser = SearchBrowser("solar system", MATCHES, OpenRecorder())

    async def steps(pilot: Pilot[None]) -> None:
        text = preview_text(browser)
        assert "/notes/a.md" in text
        assert "90% similar" in text
        assert "2 of the results are from this file" in text
        assert "The solar system has eight planets." in text

    run_browser(browser, steps)


def test_browser__arrow_down__previews_next_chunk() -> None:
    """Follow the highlighted chunk in the preview."""
    browser = SearchBrowser("planet", MATCHES, OpenRecorder())

    async def steps(pilot: Pilot[None]) -> None:
        await pilot.press("down")
        text = preview_text(browser)
        assert "Mars is the fourth planet." in text
        assert "of the results are from this file" not in text

    run_browser(browser, steps)


def test_browser__enter__opens_file_of_highlighted_chunk_and_stays_open() -> None:
    """Open the file of the chunk under the cursor, and keep the list for more picks."""
    opener = OpenRecorder()
    browser = SearchBrowser("planet", MATCHES, opener)

    async def steps(pilot: Pilot[None]) -> None:
        await pilot.press("down", "enter", "down", "enter")
        assert browser.is_running
        assert browser.query_one("#results", ListView).index == 2

    run_browser(browser, steps)

    assert opener.opened == [Path("/notes/b.md"), Path("/notes/a.md")]


def test_browser__list__shows_each_chunk_with_its_file() -> None:
    """List every chunk, also several of one file, in the order of the search."""
    browser = SearchBrowser("planet", MATCHES, OpenRecorder())

    async def steps(pilot: Pilot[None]) -> None:
        assert len(browser.query_one("#results", ListView).children) == len(MATCHES)

    run_browser(browser, steps)


def test_browser__text_in_several_files__counts_them_in_the_list_and_names_them_in_the_preview() -> None:
    """Show the number of the other files in the row, and their paths above the text."""
    result = chunk("/notes/a.md", "The plan.", also_in=("/notes/b.md", "/notes/c.md"))
    browser = SearchBrowser("plan", [result], OpenRecorder())

    async def steps(pilot: Pilot[None]) -> None:
        assert "/notes/a.md + 2 more files" in str(browser.query("#results Label").first(Label).render())
        assert "/notes/a.md\nalso in /notes/b.md\nalso in /notes/c.md" in preview_text(browser)

    run_browser(browser, steps)


def test_browser__path_with_square_brackets__notifies_as_plain_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Show the opened path as plain text, because Textual reads "[/draft]" in a file name as a broken markup tag."""
    notices: list[tuple[str, object]] = []
    browser = SearchBrowser("plan", [chunk("/notes/[/draft] plan.md", "The plan.")], OpenRecorder())
    monkeypatch.setattr(browser, "notify", lambda message, **kwargs: notices.append((message, kwargs.get("markup"))))

    async def steps(pilot: Pilot[None]) -> None:
        await pilot.press("enter")

    run_browser(browser, steps)

    assert notices == [(f"opened {Path('/notes/[/draft] plan.md')}", False)]


def test_browser__query_without_long_words__marks_nothing() -> None:
    """Leave the preview unmarked when no query word is long enough."""
    browser = SearchBrowser("AI", MATCHES, OpenRecorder())

    async def steps(pilot: Pilot[None]) -> None:
        body = browser.query_one("#preview-text", Static).render()
        assert "The solar system has eight planets." in str(body)
        assert not [span for span in getattr(body, "spans", []) if span.style == "bold reverse"]

    run_browser(browser, steps)


@pytest.mark.parametrize("key", ["q", "escape"])
def test_browser__quit_key__closes_without_opening(key: str) -> None:
    """Close the browser with q or Escape."""
    opener = OpenRecorder()
    browser = SearchBrowser("planet", MATCHES, opener)

    async def steps(pilot: Pilot[None]) -> None:
        await pilot.press(key)
        await pilot.pause()
        assert not browser.is_running

    run_browser(browser, steps)

    assert opener.opened == []


def test_browse_results__no_matches__prints_message(capsys: pytest.CaptureFixture[str]) -> None:
    """Print a message instead of an empty list."""
    browse_results("planet", [], OpenRecorder())

    assert capsys.readouterr().out == "No matching chunks.\n"


def test_query_words__short_words__are_left_out() -> None:
    """Mark only the words that are long enough to mean something."""
    assert query_words("a map of the solar-system") == ["map", "the", "solar", "system"]


def test_display_path__inside_home__starts_with_tilde() -> None:
    """Shorten a path in the home folder."""
    assert display_path(str(Path.home() / "notes" / "a.md")) == str(Path("~") / "notes" / "a.md")


def test_display_path__outside_home__stays_unchanged() -> None:
    """Keep a path outside the home folder as it is."""
    assert display_path("/srv/notes/a.md") == "/srv/notes/a.md"


MATCHES = [
    chunk("/notes/a.md", "The solar system has eight planets.", distance=0.1),
    chunk("/notes/b.md", "Mars is the fourth planet.", distance=0.2),
    chunk("/notes/a.md", "Jupiter is the largest planet.", distance=0.3),
]
"""Three chunks of two files, nearest first."""
