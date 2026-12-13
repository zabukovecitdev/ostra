import pytest
from conftest import WordTokenizer

from ostra.enums.chunking_strategy import ChunkingStrategy
from ostra.services.ingestion.chunker import Chunker
from ostra.services.ingestion.chunker_selection import select_chunker
from ostra.services.ingestion.markdown_chunker import MarkdownChunker
from ostra.services.ingestion.recursive_chunker import RecursiveChunker
from ostra.services.ingestion.text_chunker import TextChunker
from ostra.services.ingestion.token_window_chunker import TokenWindowChunker


@pytest.mark.parametrize("extension", [".md", ".MD", ".markdown"])
@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_select_chunker__markdown_extension__returns_markdown_chunker(
    extension: str, strategy: ChunkingStrategy
) -> None:
    """Chunk a Markdown file at its headings, whatever the letter case of the extension and the strategy."""
    assert isinstance(select_chunker(extension, 10, 2, WordTokenizer(), strategy), MarkdownChunker)


@pytest.mark.parametrize("extension", [".txt", ".pdf", ""])
def test_select_chunker__other_extension__returns_text_chunker(extension: str) -> None:
    """Keep the word chunker for every other file and for a document without an extension, by default."""
    assert isinstance(select_chunker(extension, 10, 2, WordTokenizer()), TextChunker)


@pytest.mark.parametrize(
    ("strategy", "chunker_type"),
    [
        (ChunkingStrategy.WORDS, TextChunker),
        (ChunkingStrategy.WORDS_SPLIT_LONG, TextChunker),
        (ChunkingStrategy.RECURSIVE, RecursiveChunker),
        (ChunkingStrategy.TOKEN_WINDOWS, TokenWindowChunker),
    ],
)
def test_select_chunker__strategy__returns_its_chunker_for_text(strategy: ChunkingStrategy, chunker_type: type) -> None:
    """Give a file that is not Markdown the chunker of the configured strategy."""
    assert isinstance(select_chunker(".txt", 10, 2, WordTokenizer(), strategy), chunker_type)


def test_select_chunker__words_split_long__splits_a_word_over_the_budget() -> None:
    """Cut a word longer than the budget only with the words-split-long strategy."""
    chunker = select_chunker(".txt", 3, 0, CharacterTokenizer(), ChunkingStrategy.WORDS_SPLIT_LONG)

    assert list(chunker.chunk_text("abcdefgh")) == ["abc", "def", "gh"]


def test_chunker__subclass_without_chunk_text__cannot_be_created() -> None:
    """Make every chunker implement chunk_text, so that a missing one fails when it is built, not when it is used."""

    class Incomplete(Chunker):
        pass

    with pytest.raises(TypeError, match="chunk_text"):
        Incomplete()


class CharacterTokenizer(WordTokenizer):
    """Count each character that is not whitespace as one token."""

    def count_tokens(self, text: str) -> int:
        """Return the number of characters that are not whitespace."""
        return len("".join(text.split()))
