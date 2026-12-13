import pytest
from conftest import WordTokenizer

from ostra.services.ingestion.markdown_splitter import MarkdownSplitter
from ostra.services.ingestion.splitter_factory import build_splitters
from ostra.services.ingestion.text_splitter import TextSplitter


@pytest.mark.parametrize("extension", [".md", ".MD", ".markdown"])
def test_build_splitters__markdown_extension__gets_the_markdown_splitter(extension: str) -> None:
    """Split a Markdown file at its headings, whatever the letter case of the extension."""
    assert isinstance(build_splitters(10, 2, WordTokenizer()).get(extension), MarkdownSplitter)


@pytest.mark.parametrize("extension", [".txt", ".pdf", ""])
def test_build_splitters__other_extension__gets_the_text_splitter(extension: str) -> None:
    """Keep the word splitter for every other file and for a document without an extension."""
    assert isinstance(build_splitters(10, 2, WordTokenizer()).get(extension), TextSplitter)


def test_build_splitters__same_extension_twice__returns_the_same_splitter() -> None:
    """Build each splitter once and return it for every document."""
    splitters = build_splitters(10, 2, WordTokenizer())

    assert splitters.get(".md") is splitters.get(".markdown")
    assert splitters.get(".txt") is splitters.get("")
