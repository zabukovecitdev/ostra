from collections.abc import Callable

from ostra.services.ingestion.chunker import Chunker
from ostra.services.ingestion.markdown_chunker import MarkdownChunker
from ostra.services.ingestion.text_chunker import TextChunker

MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown"})
"""The file extensions, in lowercase, whose files are chunked as Markdown."""


def select_chunker(
    extension: str, chunk_size_tokens: int, chunk_overlap_tokens: int, count_tokens: Callable[[str], int]
) -> Chunker:
    """Return the chunker for a file extension.

    A Markdown file gets the Markdown chunker. Every other file, and a document without an extension, gets the
    word chunker, which splits the text the same way as before chunkers were selected.

    Args:
        extension: The file extension with its dot, such as .md, in any letter case. An empty string means none.
        chunk_size_tokens: The chunk size in tokens.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        count_tokens: Counts the model tokens of a text.

    Returns:
        The chunker for files with the extension.
    """
    if extension.lower() in MARKDOWN_EXTENSIONS:
        return MarkdownChunker(chunk_size_tokens, chunk_overlap_tokens, count_tokens)

    return TextChunker(chunk_size_tokens, chunk_overlap_tokens, count_tokens)
