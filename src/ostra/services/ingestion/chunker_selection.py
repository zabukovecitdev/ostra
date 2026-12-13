from ostra.enums.chunking_strategy import ChunkingStrategy
from ostra.providers.tokenizers.tokenizer import Tokenizer
from ostra.services.ingestion.chunker import Chunker
from ostra.services.ingestion.markdown_chunker import MarkdownChunker
from ostra.services.ingestion.recursive_chunker import RecursiveChunker
from ostra.services.ingestion.text_chunker import TextChunker
from ostra.services.ingestion.token_window_chunker import TokenWindowChunker

MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown"})
"""The file extensions, in lowercase, whose files are chunked as Markdown."""


def select_chunker(
    extension: str,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    tokenizer: Tokenizer,
    strategy: ChunkingStrategy = ChunkingStrategy.WORDS,
) -> Chunker:
    """Return the chunker for a file extension.

    A Markdown file gets the Markdown chunker, whatever the strategy. Every other file, and a document without an
    extension, gets the chunker of the strategy. The default strategy splits the text the same way as before
    chunkers were selected.

    Args:
        extension: The file extension with its dot, such as .md, in any letter case. An empty string means none.
        chunk_size_tokens: The chunk size in tokens.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        tokenizer: The tokenizer of the embedding model.
        strategy: How a file that is not Markdown is split.

    Returns:
        The chunker for files with the extension.
    """
    count_tokens = tokenizer.count_tokens
    if extension.lower() in MARKDOWN_EXTENSIONS:
        return MarkdownChunker(chunk_size_tokens, chunk_overlap_tokens, count_tokens)

    if strategy is ChunkingStrategy.RECURSIVE:
        return RecursiveChunker(chunk_size_tokens, chunk_overlap_tokens, count_tokens)

    if strategy is ChunkingStrategy.TOKEN_WINDOWS:
        return TokenWindowChunker(chunk_size_tokens, chunk_overlap_tokens, tokenizer.token_spans)

    split_long_words = strategy is ChunkingStrategy.WORDS_SPLIT_LONG
    return TextChunker(chunk_size_tokens, chunk_overlap_tokens, count_tokens, split_long_words=split_long_words)
