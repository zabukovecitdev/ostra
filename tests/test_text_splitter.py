import pytest

from ostra.services.ingestion.text_splitter import TextSplitter


def chunk(words: list[str], chunk_size_tokens: int, chunk_overlap_tokens: int) -> list[str]:
    """Split the words with a splitter and return the chunk texts."""
    splitter = TextSplitter(chunk_size_tokens, chunk_overlap_tokens, count_tokens=one_token_per_word)
    return list(splitter.stream_chunks(iter(words)))


def one_token_per_word(word: str) -> int:
    """Count each word as one token so that the budgets are easy to follow in the tests."""
    return 1


def test_stream_chunks__no_words__yields_nothing() -> None:
    """Yield no chunk when there are no words."""
    assert chunk([], 3, 1) == []


def test_stream_chunks__fewer_words_than_size__yields_one_chunk() -> None:
    """Yield one chunk with all words when the text is shorter than the chunk size."""
    assert chunk(["a", "b"], 3, 1) == ["a b"]


def test_stream_chunks__exactly_one_chunk__yields_no_repeated_tail() -> None:
    """Yield one chunk and no extra chunk when the words fill exactly one chunk."""
    assert chunk(["a", "b", "c"], 3, 1) == ["a b c"]


def test_stream_chunks__overlap_set__repeats_last_words_in_next_chunk() -> None:
    """Start each chunk with the last words of the previous chunk."""
    assert chunk(["a", "b", "c", "d", "e"], 3, 1) == ["a b c", "c d e"]


def test_stream_chunks__no_overlap__yields_consecutive_chunks() -> None:
    """Yield chunks without repeated words when the overlap is 0."""
    assert chunk(["a", "b", "c", "d"], 2, 0) == ["a b", "c d"]


def test_stream_chunks__partial_last_chunk__yields_only_new_words_at_end() -> None:
    """Yield the final chunk with the overlap words and the words that follow them."""
    assert chunk(["a", "b", "c", "d", "e", "f"], 4, 1) == ["a b c d", "d e f"]


def test_stream_chunks__overlap_only_left__yields_no_extra_chunk() -> None:
    """Yield no extra chunk when the words after the last full chunk are all overlap words."""
    assert chunk(["a", "b", "c", "d"], 3, 2) == ["a b c", "b c d"]


def test_stream_chunks__generator_input__yields_chunks_in_order() -> None:
    """Accept a generator of words and yield the chunks in reading order."""
    words = (word for word in ["a", "b", "c", "d"])

    chunks = list(TextSplitter(3, 1, count_tokens=one_token_per_word).stream_chunks(words))

    assert chunks == ["a b c", "c d"]


@pytest.mark.parametrize("chunk_size_tokens", [0, -1])
def test_text_splitter__chunk_size_below_one__raises_value_error(chunk_size_tokens: int) -> None:
    """Raise ValueError when the chunk size is below one token."""
    with pytest.raises(ValueError, match="at least 1 token"):
        TextSplitter(chunk_size_tokens, 0, count_tokens=one_token_per_word)


def test_text_splitter__overlap_equal_to_size__raises_value_error() -> None:
    """Raise ValueError when the overlap is not smaller than the chunk size."""
    with pytest.raises(ValueError, match="smaller than the chunk size"):
        TextSplitter(3, 3, count_tokens=one_token_per_word)


def test_text_splitter__negative_overlap__raises_value_error() -> None:
    """Raise ValueError when the overlap is negative."""
    with pytest.raises(ValueError, match="at least 0"):
        TextSplitter(3, -1, count_tokens=one_token_per_word)


def test_split_text__text_with_line_breaks__yields_the_chunks_of_its_words() -> None:
    """Split the text at any whitespace and chunk the words, as the pipeline did before splitters were selected."""
    splitter = TextSplitter(3, 1, count_tokens=one_token_per_word)

    chunks = list(splitter.split_text("# a\n\nb  c\td"))

    assert chunks == list(splitter.stream_chunks(iter(["#", "a", "b", "c", "d"])))
