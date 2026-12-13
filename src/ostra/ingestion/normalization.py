import re
import unicodedata

LINE_BREAK = re.compile(r"\r\n?")
"""A Windows or old Mac line ending, which becomes a single newline."""
HORIZONTAL_WHITESPACE = re.compile(r"[^\S\n]+")
"""A run of whitespace other than a newline, such as double spaces, tabs or no-break spaces."""


def normalize_chunk(text: str) -> str:
    """Normalize the text of one chunk before it is hashed, checked for near-duplicates, embedded and stored.

    The steps, in order: newline line endings, one space for each run of other whitespace, case folding, Unicode NFC,
    and no whitespace at the ends. NFC comes after case folding, because case folding can leave a string that is not
    in NFC. A change to the steps changes the digests of the chunks, so run ostra index --reindex after the change.

    Args:
        text: The text of the chunk, as the chunker made it.

    Returns:
        The normalized text. The pipeline skips a chunk whose normalized text is empty.
    """
    text = LINE_BREAK.sub("\n", text)
    text = HORIZONTAL_WHITESPACE.sub(" ", text)
    text = unicodedata.normalize("NFC", text.casefold())
    return text.strip()
