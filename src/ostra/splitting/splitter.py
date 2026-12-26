from abc import ABC, abstractmethod
from collections.abc import Iterator

from ostra.splitting.chunk import Chunk


class Splitter(ABC):
    """Split the full text of a document into the chunks that the pipeline embeds."""

    @abstractmethod
    def split_text(self, text: str) -> Iterator[str]:
        """Yield the chunks of a text, in reading order.

        Args:
            text: The full text of a document.

        Yields:
            The text of one chunk.
        """

    def split_chunks(self, text: str) -> Iterator[Chunk]:
        """Yield the chunks of a text with where each sits in the document, in reading order.

        A splitter that knows the document's headings overrides this to fill in each chunk's heading path. The
        others yield the chunks of split_text with an empty heading path.

        Args:
            text: The full text of a document.

        Yields:
            One chunk, with the same text that split_text yields for it.
        """
        for chunk_text in self.split_text(text):
            yield Chunk(chunk_text)
