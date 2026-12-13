from ostra.enums.chunking_strategy import ChunkingStrategy
from ostra.providers.tokenizers.tokenizer import Tokenizer
from ostra.services.ingestion.markdown_splitter import MarkdownSplitter
from ostra.services.ingestion.recursive_splitter import RecursiveSplitter
from ostra.services.ingestion.splitter import Splitter
from ostra.services.ingestion.splitter_registry import ExtensionSplitter, SplitterRegistry
from ostra.services.ingestion.text_splitter import TextSplitter
from ostra.services.ingestion.token_window_splitter import TokenWindowSplitter

MARKDOWN_EXTENSIONS = (".md", ".markdown")
"""The file extensions whose files are split as Markdown."""


def build_splitters(
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    tokenizer: Tokenizer,
    strategy: ChunkingStrategy = ChunkingStrategy.WORDS,
) -> SplitterRegistry:
    """Build each splitter once, with the chunk settings, and register it for its file extensions.

    A Markdown file gets the Markdown splitter, whatever the strategy. Every other file, and a document without an
    extension, gets the splitter of the strategy. The default strategy splits the text the same way as before
    splitters were selected.

    Args:
        chunk_size_tokens: The chunk size in tokens.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        tokenizer: The tokenizer of the embedding model.
        strategy: How a file that is not Markdown is split.

    Returns:
        The splitters, to look up by file extension.
    """
    markdown = MarkdownSplitter(chunk_size_tokens, chunk_overlap_tokens, tokenizer.count_tokens)
    text = _text_splitter(chunk_size_tokens, chunk_overlap_tokens, tokenizer, strategy)
    return SplitterRegistry(default=text, routes=[ExtensionSplitter(MARKDOWN_EXTENSIONS, markdown)])


def _text_splitter(
    chunk_size_tokens: int, chunk_overlap_tokens: int, tokenizer: Tokenizer, strategy: ChunkingStrategy
) -> Splitter:
    """Build the splitter of a strategy, for the files that are not Markdown.

    Args:
        chunk_size_tokens: The chunk size in tokens.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        tokenizer: The tokenizer of the embedding model.
        strategy: How the files are split.

    Returns:
        The splitter.
    """
    if strategy is ChunkingStrategy.RECURSIVE:
        return RecursiveSplitter(chunk_size_tokens, chunk_overlap_tokens, tokenizer.count_tokens)

    if strategy is ChunkingStrategy.TOKEN_WINDOWS:
        return TokenWindowSplitter(chunk_size_tokens, chunk_overlap_tokens, tokenizer.token_spans)

    split_long_words = strategy is ChunkingStrategy.WORDS_SPLIT_LONG
    return TextSplitter(
        chunk_size_tokens, chunk_overlap_tokens, tokenizer.count_tokens, split_long_words=split_long_words
    )
