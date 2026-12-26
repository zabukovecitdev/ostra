from ostra.splitting.chunk import Chunk
from ostra.splitting.recursive_splitter import RecursiveSplitter


def test_split_chunks__splitter_without_headings__yields_split_text_with_empty_heading_paths() -> None:
    """Wrap each chunk text of split_text in a chunk with no heading path by default."""
    splitter = RecursiveSplitter(4, 0, lambda text: len(text.split()))

    chunks = list(splitter.split_chunks("One two three.\n\nFour five six."))

    assert chunks == [Chunk("One two three."), Chunk("Four five six.")]
