import pytest
from conftest import WordTokenizer

from ostra.enums.chunking_strategy import ChunkingStrategy
from ostra.services.ingestion.markdown_splitter import MarkdownSplitter
from ostra.services.ingestion.recursive_splitter import RecursiveSplitter
from ostra.services.ingestion.splitter_factory import build_splitters
from ostra.services.ingestion.text_splitter import TextSplitter
from ostra.services.ingestion.token_window_splitter import TokenWindowSplitter


@pytest.mark.parametrize("extension", [".md", ".MD", ".markdown"])
@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_build_splitters__markdown_extension__gets_the_markdown_splitter(
    extension: str, strategy: ChunkingStrategy
) -> None:
    """Split a Markdown file at its headings, whatever the letter case of the extension and the strategy."""
    assert isinstance(build_splitters(10, 2, WordTokenizer(), strategy).get(extension), MarkdownSplitter)


@pytest.mark.parametrize("extension", [".txt", ".pdf", ""])
def test_build_splitters__other_extension__gets_the_text_splitter(extension: str) -> None:
    """Keep the word splitter for every other file and for a document without an extension, by default."""
    assert isinstance(build_splitters(10, 2, WordTokenizer()).get(extension), TextSplitter)


@pytest.mark.parametrize(
    ("strategy", "splitter_type"),
    [
        (ChunkingStrategy.WORDS, TextSplitter),
        (ChunkingStrategy.WORDS_SPLIT_LONG, TextSplitter),
        (ChunkingStrategy.RECURSIVE, RecursiveSplitter),
        (ChunkingStrategy.TOKEN_WINDOWS, TokenWindowSplitter),
    ],
)
def test_build_splitters__strategy__gets_its_splitter_for_text(strategy: ChunkingStrategy, splitter_type: type) -> None:
    """Give a file that is not Markdown the splitter of the configured strategy."""
    assert isinstance(build_splitters(10, 2, WordTokenizer(), strategy).get(".txt"), splitter_type)


def test_build_splitters__words_split_long__splits_a_word_over_the_budget() -> None:
    """Cut a word longer than the budget only with the words-split-long strategy."""
    splitter = build_splitters(3, 0, CharacterTokenizer(), ChunkingStrategy.WORDS_SPLIT_LONG).get(".txt")

    assert list(splitter.split_text("abcdefgh")) == ["abc", "def", "gh"]


def test_build_splitters__same_extension_twice__returns_the_same_splitter() -> None:
    """Build each splitter once and return it for every document."""
    splitters = build_splitters(10, 2, WordTokenizer())

    assert splitters.get(".md") is splitters.get(".markdown")
    assert splitters.get(".txt") is splitters.get("")


class CharacterTokenizer(WordTokenizer):
    """Count each character that is not whitespace as one token."""

    def count_tokens(self, text: str) -> int:
        """Return the number of characters that are not whitespace."""
        return len("".join(text.split()))
