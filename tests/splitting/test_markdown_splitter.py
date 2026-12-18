from ostra.splitting.markdown_splitter import MarkdownSplitter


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


def test_split_chunks__nested_headings__gives_each_chunk_its_heading_path() -> None:
    """Give each chunk the headings above it, from the top level down, and keep the heading line in its text."""
    text = "\n\n".join(
        ["Intro.", "# Fruit", "Apples are red.", "## Pears", "Pears are green.", "### Ripe", "Soft.", "# Veg", "Leeks."]
    )

    chunks = list(MarkdownSplitter(50, 0, count_tokens=count_words).split_chunks(text))

    assert [(item.text, item.heading_path) for item in chunks] == [
        ("Intro.", ()),
        ("# Fruit\n\nApples are red.", ("Fruit",)),
        ("## Pears\n\nPears are green.", ("Fruit", "Pears")),
        ("### Ripe\n\nSoft.", ("Fruit", "Pears", "Ripe")),
        ("# Veg\n\nLeeks.", ("Veg",)),
    ]


def test_split_chunks__long_section__gives_every_piece_the_heading_path() -> None:
    """Give each piece of a section that is split to the budget the heading path of the section."""
    text = "# Notes\n\n## Week\n\n" + "\n\n".join(f"Paragraph {number} has five words." for number in range(6))

    chunks = list(MarkdownSplitter(12, 0, count_tokens=count_words).split_chunks(text))

    assert len(chunks) > 1
    assert all(item.heading_path == ("Notes", "Week") for item in chunks[1:])


def test_split_chunks__same_texts_as_split_text() -> None:
    """Yield the same chunk texts from split_chunks as from split_text."""
    text = "# Fruit\n\nApples are red.\n\n## Pears\n\n" + " ".join(["Pears are green."] * 10)
    splitter = MarkdownSplitter(8, 2, count_tokens=count_words)

    assert [item.text for item in splitter.split_chunks(text)] == list(splitter.split_text(text))
