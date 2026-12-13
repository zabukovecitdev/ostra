from ostra.services.ingestion.markdown_splitter import MarkdownSplitter


def chunk(text: str, chunk_size_tokens: int = 50, chunk_overlap_tokens: int = 0) -> list[str]:
    """Split a Markdown text with a splitter that counts words as tokens."""
    return list(MarkdownSplitter(chunk_size_tokens, chunk_overlap_tokens, count_tokens=count_words).split_text(text))


def count_words(text: str) -> int:
    """Count each word as one token so that the budgets are easy to follow in the tests."""
    return len(text.split())


def test_split_text__two_headings__yields_one_chunk_per_section_with_its_heading() -> None:
    """Cut the text at each heading and keep the heading line at the start of its section."""
    text = "# Fruit\n\nApples are red.\n\n## Pears\n\nPears are green."

    assert chunk(text) == ["# Fruit\n\nApples are red.", "## Pears\n\nPears are green."]


def test_split_text__long_section__splits_it_within_the_token_budget() -> None:
    """Split a section that is over the budget into chunks that each fit it."""
    text = "# Notes\n\n" + "\n\n".join(f"Paragraph {number} has five words." for number in range(6))

    chunks = chunk(text, chunk_size_tokens=12)

    assert len(chunks) > 1
    assert all(count_words(text) <= 12 for text in chunks)
    assert chunks[0].startswith("# Notes")
    assert all(text.endswith("five words.") for text in chunks)


def test_split_text__empty_text__yields_nothing() -> None:
    """Yield no chunk for an empty file."""
    assert chunk("") == []
