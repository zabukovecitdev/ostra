def normalize_chunk(text: str) -> str:
    """Normalize the text of one chunk before it is hashed, checked for near-duplicates, embedded and stored.

    The ingestion pipeline calls it on every chunk. It returns the text unchanged for now. A change to it changes the
    digests of the chunks, so run ostra index --reindex after the change.

    Args:
        text: The text of the chunk, as the chunker made it.

    Returns:
        The normalized text. The pipeline skips a chunk whose normalized text is empty.
    """
    return _normalize(text)


def _normalize(text: str) -> str:
    return text.lower()
