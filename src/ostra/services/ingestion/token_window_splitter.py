from collections.abc import Callable, Iterator

from ostra.services.ingestion.splitter import Splitter

TokenSpans = Callable[[str], list[tuple[int, int]]]
"""Returns the start and end character offset of each model token of a text."""


class TokenWindowSplitter(Splitter):
    """Cut a text into windows of a fixed number of model tokens, with an overlap, ignoring word boundaries.

    Each chunk is the slice of the original text from its first to its last token, so no text is lost or changed
    by decoding.
    """

    def __init__(self, chunk_size_tokens: int, chunk_overlap_tokens: int, token_spans: TokenSpans) -> None:
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError(
                "Chunk overlap must be at least 0 and smaller than the chunk size. "
                f"ChunkOverlapTokens={chunk_overlap_tokens} ChunkSizeTokens={chunk_size_tokens}"
            )

        self._chunk_size_tokens = chunk_size_tokens
        self._step = chunk_size_tokens - chunk_overlap_tokens
        self._token_spans = token_spans

    def split_text(self, text: str) -> Iterator[str]:
        """Yield the windows of a text, in reading order.

        Args:
            text: The full text of a document.

        Yields:
            The text of one window, stripped of the whitespace at its ends.
        """
        spans = self._token_spans(text)
        for start in range(0, len(spans), self._step):
            window = spans[start : start + self._chunk_size_tokens]
            chunk = text[window[0][0] : window[-1][1]].strip()
            if chunk:
                yield chunk

            if start + self._chunk_size_tokens >= len(spans):
                return
