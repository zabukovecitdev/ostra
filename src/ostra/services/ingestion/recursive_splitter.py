from collections.abc import Callable, Iterator

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ostra.services.ingestion.splitter import Splitter

RECURSIVE_SEPARATORS = ["\n\n", "\n", " ", ""]
"""Where a text is split, the first that fits the budget: paragraphs, then lines, words and characters."""


class RecursiveSplitter(Splitter):
    """Split a text at paragraphs, then lines, then words, then characters, until each chunk fits the token budget.

    LangChain's RecursiveCharacterTextSplitter does the work, with the model's token count as its length.
    """

    def __init__(self, chunk_size_tokens: int, chunk_overlap_tokens: int, count_tokens: Callable[[str], int]) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            separators=RECURSIVE_SEPARATORS,
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            length_function=count_tokens,
        )

    def split_text(self, text: str) -> Iterator[str]:
        """Yield the chunks of a text, in reading order.

        Args:
            text: The full text of a document.

        Yields:
            The text of one chunk, with its line breaks.
        """
        yield from self._splitter.split_text(text)
