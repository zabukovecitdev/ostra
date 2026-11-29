import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

import pypdfium2 as pdfium

logger = logging.getLogger(__name__)

# Reads the text of one file. None means the file has no text to index and is skipped.
FileReader = Callable[[Path], str | None]

# Pages are joined like paragraphs, so that the chunker can split between them.
PAGE_SEPARATOR = "\n\n"


def read_text_file(file_path: Path) -> str:
    """Read a text file as UTF-8 and replace the bytes that cannot be decoded.

    Args:
        file_path: Location of the file.

    Returns:
        The text of the file.
    """
    return file_path.read_text(encoding="utf-8", errors="replace")


def read_pdf_file(file_path: Path) -> str | None:
    """Read the text layer of a PDF file, page by page.

    A PDF that cannot be read, such as a damaged or password-protected file, is skipped with a warning, so that it
    does not stop the indexing of the other files. So is a PDF without text, such as a scanned document, because
    reading it needs OCR.

    Args:
        file_path: Location of the PDF file.

    Returns:
        The text of the pages, separated by a blank line, or None when the file is skipped.
    """
    try:
        text = _extract_pdf_text(file_path)
    # OSError covers a file that was removed or cannot be opened after the folder was listed.
    except (pdfium.PdfiumError, OSError) as error:
        logger.warning("PDF cannot be read. Skipping it. Path=%s Error=%s", file_path, error)
        return None

    if not text.strip():
        logger.warning("PDF has no text layer, for example because it is scanned. Skipping it. Path=%s", file_path)
        return None

    return text


def _extract_pdf_text(file_path: Path) -> str:
    """Return the text of every page of a PDF, with Unix line endings.

    Raises:
        PdfiumError: When PDFium cannot open the file or read a page.
        OSError: When the file cannot be opened.
    """
    document = pdfium.PdfDocument(file_path)
    try:
        return PAGE_SEPARATOR.join(_page_text(document, index) for index in range(len(document)))
    finally:
        document.close()


def _page_text(document: pdfium.PdfDocument, index: int) -> str:
    """Return the text of one page. PDFium ends lines with \\r\\n, which becomes \\n."""
    page = document[index]
    try:
        text_page = page.get_textpage()
        try:
            return text_page.get_text_range().replace("\r\n", "\n").strip()
        finally:
            text_page.close()
    finally:
        page.close()


# The reader of each file extension that ostra indexes, in lower case.
FILE_READERS: Mapping[str, FileReader] = MappingProxyType(
    {
        ".txt": read_text_file,
        ".md": read_text_file,
        ".csv": read_text_file,
        ".pdf": read_pdf_file,
    }
)
