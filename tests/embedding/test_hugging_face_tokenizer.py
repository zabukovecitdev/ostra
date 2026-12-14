from pathlib import Path

from ostra.embedding.tokenizers.hugging_face_tokenizer import HuggingFaceTokenizer

DATA_DIRECTORY = Path(__file__).parent.parent / "data"
"""Folder of the sample files of the tests."""


def test_count_tokens__plain_words__counts_word_pieces_without_special_tokens() -> None:
    """Count each word and each punctuation mark as a token, without the [CLS] and [SEP] tokens."""
    counter = HuggingFaceTokenizer("mxbai-embed-large-v1/tokenizer.json")

    assert counter.count_tokens("hello, world!") == 4


def test_count_tokens__split_words__counts_each_word_piece() -> None:
    """Count the word pieces of a word that the vocabulary splits."""
    counter = HuggingFaceTokenizer("mxbai-embed-large-v1/tokenizer.json")

    assert counter.count_tokens("don't") == 3


def test_count_tokens__word_by_word__matches_whole_text_count() -> None:
    """Return the same total when each word is counted separately and when the whole text is counted."""
    counter = HuggingFaceTokenizer("mxbai-embed-large-v1/tokenizer.json")
    text = (DATA_DIRECTORY / "river_ecosystems_field_guide.txt").read_text()

    per_word_total = sum(counter.count_tokens(word) for word in text.split())

    assert per_word_total == counter.count_tokens(text)


def test_count_tokens__bge_m3_slovene_text__word_by_word_matches_whole_text_count() -> None:
    """Return the same total for the bge-m3 tokenizer, which marks word starts with a prefix character."""
    counter = HuggingFaceTokenizer("bge-m3/tokenizer.json")
    text = "Ljubljana je glavno mesto Slovenije. Čez Šmarno goro vodi pot, ki je dolga dva kilometra."

    per_word_total = sum(counter.count_tokens(word) for word in text.split())

    assert per_word_total == counter.count_tokens(text)


def test_token_spans__text__gives_one_span_per_counted_token_within_the_text() -> None:
    """Return as many spans as count_tokens counts, each a slice of the text, in order."""
    tokenizer = HuggingFaceTokenizer("potion-multilingual-128M/tokenizer.json")
    text = "Ostra indexes notes.\n\nIt splits them into chunks."

    spans = tokenizer.token_spans(text)

    assert len(spans) == tokenizer.count_tokens(text)
    assert all(0 <= start <= end <= len(text) for start, end in spans)
    assert [start for start, _ in spans] == sorted(start for start, _ in spans)
