import pytest

from ostra.services.ingestion.chunker_selection import select_chunker
from ostra.services.ingestion.markdown_chunker import MarkdownChunker
from ostra.services.ingestion.text_chunker import TextChunker


@pytest.mark.parametrize("extension", [".md", ".MD", ".markdown"])
def test_select_chunker__markdown_extension__returns_markdown_chunker(extension: str) -> None:
    """Chunk a Markdown file at its headings, whatever the letter case of the extension."""
    assert isinstance(select_chunker(extension, 10, 2, count_tokens=len), MarkdownChunker)


@pytest.mark.parametrize("extension", [".txt", ".pdf", ""])
def test_select_chunker__other_extension__returns_text_chunker(extension: str) -> None:
    """Keep the word chunker for every other file and for a document without an extension."""
    assert isinstance(select_chunker(extension, 10, 2, count_tokens=len), TextChunker)
