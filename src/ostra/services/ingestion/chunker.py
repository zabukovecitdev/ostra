from abc import ABC, abstractmethod
from collections.abc import Iterator


class Chunker(ABC):
    """Split the full text of a document into the chunks that the pipeline embeds."""

    @abstractmethod
    def chunk_text(self, text: str) -> Iterator[str]:
        """Yield the chunks of a text, in reading order.

        Args:
            text: The full text of a document.

        Yields:
            The text of one chunk.
        """
