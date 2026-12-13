from collections.abc import Iterator
from typing import Protocol


class Chunker(Protocol):
    """Split the full text of a document into the chunks that the pipeline embeds."""

    def chunk_text(self, text: str) -> Iterator[str]:
        """Yield the chunks of a text, in reading order.

        Args:
            text: The full text of a document.

        Yields:
            The text of one chunk.
        """
        ...
