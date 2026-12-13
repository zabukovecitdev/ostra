from collections.abc import Callable, Iterable, Iterator

from ostra.services.ingestion.splitter import Splitter


class TextSplitter(Splitter):
    """Split a stream of words into chunks of a fixed token budget with an overlap between chunks.

    A word is never split, unless split_long_words is on: then a word that alone is over the budget is cut into
    pieces that fit it, so that no chunk is over the budget.
    """

    def __init__(
        self,
        chunk_size_tokens: int,
        chunk_overlap_tokens: int,
        count_tokens: Callable[[str], int],
        split_long_words: bool = False,
    ) -> None:
        if chunk_size_tokens < 1:
            raise ValueError(f"Chunk size must be at least 1 token. ChunkSizeTokens={chunk_size_tokens}")

        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError(
                "Chunk overlap must be at least 0 and smaller than the chunk size. "
                f"ChunkOverlapTokens={chunk_overlap_tokens} ChunkSizeTokens={chunk_size_tokens}"
            )

        self._chunk_size_tokens = chunk_size_tokens
        self._chunk_overlap_tokens = chunk_overlap_tokens
        self._count_tokens = count_tokens
        self._split_long_words = split_long_words

    def split_text(self, text: str) -> Iterator[str]:
        """Split a text at whitespace and yield the chunks of its words.

        Args:
            text: The full text of a document.

        Yields:
            The text of one chunk.
        """
        words: Iterable[str] = text.split()
        if self._split_long_words:
            words = (piece for word in words for piece in self._fitting_pieces(word))

        yield from self.stream_chunks(iter(words))

    def stream_chunks(self, words: Iterable[str]) -> Iterator[str]:
        """Yield each chunk of words, joined with single spaces.

        A chunk ends before a word that would push it over the token budget. The next chunk starts with the
        last words of the previous chunk, up to the overlap budget. No chunk repeats words that were already
        yielded, except the overlap words.

        Args:
            words: The words to split, in reading order.

        Yields:
            The text of one chunk.
        """
        buffer: list[tuple[str, int]] = []
        buffer_tokens = 0
        unyielded_words = 0
        for word in words:
            word_tokens = self._count_tokens(word)
            if buffer and buffer_tokens + word_tokens > self._chunk_size_tokens:
                yield " ".join(text for text, _ in buffer)
                kept_tokens = self._kept_overlap_tokens(word_tokens)
                while buffer and buffer_tokens > kept_tokens:
                    _, removed_tokens = buffer.pop(0)
                    buffer_tokens -= removed_tokens
                unyielded_words = 0

            buffer.append((word, word_tokens))
            buffer_tokens += word_tokens
            unyielded_words += 1

        if unyielded_words > 0:
            yield " ".join(text for text, _ in buffer)

    def _kept_overlap_tokens(self, word_tokens: int) -> int:
        """Return how many tokens of the last chunk the next chunk may start with, before the next word.

        That is the overlap. When long words are split, it is less if the overlap and the next word together would
        be over the budget, so that no chunk is over it. Without the split the overlap stays as it always was.

        Args:
            word_tokens: The tokens of the word that starts the new part of the next chunk.

        Returns:
            The most tokens to keep.
        """
        if not self._split_long_words:
            return self._chunk_overlap_tokens

        return min(self._chunk_overlap_tokens, self._chunk_size_tokens - word_tokens)

    def _fitting_pieces(self, word: str) -> Iterator[str]:
        """Yield a word whole when it fits the budget, else cut it into the longest prefixes that fit.

        Each cut finds the longest prefix that fits by binary search on its length, with the model's token count.

        Args:
            word: One whitespace word.

        Yields:
            The word, or its pieces in order. Each piece has at least one character.
        """
        rest = word
        while self._count_tokens(rest) > self._chunk_size_tokens:
            length = self._longest_fitting_prefix(rest)
            yield rest[:length]
            rest = rest[length:]

        if rest:
            yield rest

    def _longest_fitting_prefix(self, text: str) -> int:
        """Return the length of the longest prefix of a text that fits the budget, at least 1.

        Args:
            text: A text that is over the budget.

        Returns:
            The number of characters of the prefix.
        """
        low, high = 1, len(text) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if self._count_tokens(text[:middle]) <= self._chunk_size_tokens:
                low = middle
            else:
                high = middle - 1

        return low
