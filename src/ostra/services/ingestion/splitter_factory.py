from ostra.providers.tokenizers.tokenizer import Tokenizer
from ostra.services.ingestion.markdown_splitter import MarkdownSplitter
from ostra.services.ingestion.splitter_registry import ExtensionSplitter, SplitterRegistry
from ostra.services.ingestion.text_splitter import TextSplitter

MARKDOWN_EXTENSIONS = (".md", ".markdown")
"""The file extensions whose files are split as Markdown."""


def build_splitters(chunk_size_tokens: int, chunk_overlap_tokens: int, tokenizer: Tokenizer) -> SplitterRegistry:
    """Build each splitter once, with the chunk settings, and register it for its file extensions.

    A Markdown file gets the Markdown splitter. Every other file, and a document without an extension, gets the
    word splitter, which splits the text the same way as before splitters were selected.

    Args:
        chunk_size_tokens: The chunk size in tokens.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        tokenizer: The tokenizer of the embedding model.

    Returns:
        The splitters, to look up by file extension.
    """
    count_tokens = tokenizer.count_tokens
    markdown = MarkdownSplitter(chunk_size_tokens, chunk_overlap_tokens, count_tokens)
    text = TextSplitter(chunk_size_tokens, chunk_overlap_tokens, count_tokens)
    return SplitterRegistry(default=text, routes=[ExtensionSplitter(MARKDOWN_EXTENSIONS, markdown)])
