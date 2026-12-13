import re

import pytest

from ostra.services.ingestion.token_window_splitter import TokenWindowSplitter


def word_spans(text: str) -> list[tuple[int, int]]:
    """Treat each word as one token so that the windows are easy to follow in the tests."""
    return [match.span() for match in re.finditer(r"\S+", text)]


def test_split_text__no_tokens__yields_nothing() -> None:
    """Yield no window for an empty text."""
    assert list(TokenWindowSplitter(3, 1, word_spans).split_text("  ")) == []


def test_split_text__long_text__yields_windows_with_the_overlap() -> None:
    """Start each window the chunk size minus the overlap after the last, and stop once the end is covered."""
    chunks = list(TokenWindowSplitter(3, 1, word_spans).split_text("a b c d e f g"))

    assert chunks == ["a b c", "c d e", "e f g"]


def test_split_text__keeps_the_original_text_between_tokens() -> None:
    """Slice the original text, so line breaks and punctuation inside a window stay as they were."""
    chunks = list(TokenWindowSplitter(2, 0, word_spans).split_text("one,\n\ntwo three"))

    assert chunks == ["one,\n\ntwo", "three"]


def test_init__overlap_not_below_size__raises() -> None:
    """Reject an overlap that would keep the windows from moving forward."""
    with pytest.raises(ValueError, match="overlap"):
        TokenWindowSplitter(3, 3, word_spans)
