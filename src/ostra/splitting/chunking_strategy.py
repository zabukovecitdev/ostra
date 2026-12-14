from enum import StrEnum


class ChunkingStrategy(StrEnum):
    """The ways to split a file that is not Markdown into chunks. Markdown files always use the Markdown splitter."""

    WORDS = "words"
    """Pack whitespace words up to the token budget. A word is never split, so a single word longer than the budget
    makes a chunk that is over it. The default."""
    WORDS_SPLIT_LONG = "words-split-long"
    """Pack whitespace words like words, but first cut a word that is longer than the budget into pieces that fit."""
    RECURSIVE = "recursive"
    """Split at paragraphs, then lines, then spaces, then characters, with LangChain, until each piece fits."""
    TOKEN_WINDOWS = "token-windows"
    """Cut the text into windows of exactly the budget in model tokens, with the overlap, ignoring words."""
