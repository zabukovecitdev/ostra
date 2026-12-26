from collections.abc import Callable, Iterator

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from ostra.splitting.chunk import Chunk
from ostra.splitting.splitter import Splitter

MARKDOWN_HEADINGS = [("#", "heading_1"), ("##", "heading_2"), ("###", "heading_3")]
"""The heading levels where a Markdown file is cut into sections, with the metadata key that LangChain gives each."""

PARAGRAPH_BREAK = "  \n"
"""What LangChain puts between the paragraphs of a section: it drops blank lines and ends the line before with two
spaces, a Markdown line break."""

SIZE_SEPARATORS = [PARAGRAPH_BREAK, "\n", " ", ""]
"""Where a long section is split, the first that fits the budget: paragraphs, then lines, words and characters."""


class MarkdownSplitter(Splitter):
    """Split a Markdown text at its headings, then split each long section to the token budget, with LangChain.

    Each section keeps its heading line, so that a chunk tells what part of the file it comes from. A section
    that is over the budget is split at paragraphs first, then at lines, then at words. split_chunks also gives
    each chunk the path of headings it sits under.
    """

    def __init__(self, chunk_size_tokens: int, chunk_overlap_tokens: int, count_tokens: Callable[[str], int]) -> None:
        self._section_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=MARKDOWN_HEADINGS, strip_headers=False)
        self._size_splitter = RecursiveCharacterTextSplitter(
            separators=SIZE_SEPARATORS,
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            length_function=count_tokens,
        )

    def split_text(self, text: str) -> Iterator[str]:
        """Yield the chunks of a Markdown text, in reading order.

        Args:
            text: The full text of a Markdown file.

        Yields:
            The text of one chunk, with its line breaks and a blank line between its paragraphs.
        """
        for chunk in self.split_chunks(text):
            yield chunk.text

    def split_chunks(self, text: str) -> Iterator[Chunk]:
        """Yield the chunks of a Markdown text with the headings each sits under, in reading order.

        Args:
            text: The full text of a Markdown file.

        Yields:
            One chunk: its text as split_text yields it, and the text of the level 1 to 3 headings above it, from
            the top level down.
        """
        sections = self._section_splitter.split_text(text)
        for chunk in self._size_splitter.split_documents(sections):
            yield Chunk(
                text=chunk.page_content.replace(PARAGRAPH_BREAK, "\n\n"),
                heading_path=_heading_path(chunk),
            )


def _heading_path(chunk: Document) -> tuple[str, ...]:
    """Read the headings above a chunk from the metadata that LangChain gives its section, from the top level down."""
    return tuple(str(chunk.metadata[key]) for _, key in MARKDOWN_HEADINGS if key in chunk.metadata)
