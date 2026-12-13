from ostra.services.ingestion.recursive_chunker import RecursiveChunker


def count_words(text: str) -> int:
    """Count each word as one token so that the budgets are easy to follow in the tests."""
    return len(text.split())


def test_chunk_text__paragraphs_that_fit__keeps_each_paragraph_whole() -> None:
    """Split at the blank lines first, so that a paragraph that fits stays in one chunk."""
    text = "One two three.\n\nFour five six.\n\nSeven eight nine."

    chunks = list(RecursiveChunker(4, 0, count_words).chunk_text(text))

    assert chunks == ["One two three.", "Four five six.", "Seven eight nine."]


def test_chunk_text__paragraph_over_the_budget__splits_it_at_words_within_the_budget() -> None:
    """Split a paragraph that is over the budget at spaces, and keep every chunk within it."""
    text = " ".join(f"w{number}" for number in range(20))

    chunks = list(RecursiveChunker(5, 0, count_words).chunk_text(text))

    assert len(chunks) == 4
    assert all(count_words(chunk) <= 5 for chunk in chunks)
    assert " ".join(chunks) == text


def test_chunk_text__word_over_the_budget__splits_it_at_characters() -> None:
    """Split a single word that is over the budget into characters, so no chunk is over the budget."""
    chunks = list(RecursiveChunker(3, 0, len).chunk_text("abcdefgh"))

    assert chunks == ["abc", "def", "gh"]
