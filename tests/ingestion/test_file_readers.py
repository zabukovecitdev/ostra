import logging
from pathlib import Path

import pytest
from pdf_factory import make_pdf

from ostra.ingestion.sources.file_readers import FILE_READERS, read_pdf_file, read_text_file

DATA_DIRECTORY = Path(__file__).parent.parent / "data"
"""Folder of the sample files of the tests."""


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a PDF with the given pages and return its path."""
    path.write_bytes(make_pdf(pages))
    return path


def test_read_pdf_file__pages__joins_them_with_a_blank_line(tmp_path: Path) -> None:
    """Return the text of each page in order, with a blank line between pages."""
    pdf = write_pdf(tmp_path / "a.pdf", ["Rivers carry water", "Deltas form at the mouth"])

    assert read_pdf_file(pdf) == "Rivers carry water\n\nDeltas form at the mouth"


def test_read_pdf_file__several_lines__uses_unix_line_endings(tmp_path: Path) -> None:
    """Turn the Windows line endings of PDFium into \\n."""
    pdf = write_pdf(tmp_path / "a.pdf", ["first line\nsecond line"])

    assert read_pdf_file(pdf) == "first line\nsecond line"


def test_read_pdf_file__no_text_layer__skips_with_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Skip a PDF without text, such as a scanned document, and say why."""
    pdf = write_pdf(tmp_path / "scan.pdf", ["", ""])

    with caplog.at_level(logging.WARNING):
        assert read_pdf_file(pdf) is None

    assert "no text layer" in caplog.text


def test_read_pdf_file__damaged__skips_with_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Skip a file that is not a valid PDF, instead of stopping the indexing run."""
    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"%PDF-1.4 not really a pdf")

    with caplog.at_level(logging.WARNING):
        assert read_pdf_file(pdf) is None

    assert "PDF cannot be read" in caplog.text


def test_read_pdf_file__password_protected__skips_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Skip a PDF that needs a password, instead of stopping the indexing run."""
    with caplog.at_level(logging.WARNING):
        assert read_pdf_file(DATA_DIRECTORY / "password_protected.pdf") is None

    assert "password" in caplog.text.lower()


def test_read_pdf_file__missing_file__skips_with_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Skip a PDF that was removed after the folder was listed, instead of stopping the indexing run."""
    with caplog.at_level(logging.WARNING):
        assert read_pdf_file(tmp_path / "gone.pdf") is None

    assert "PDF cannot be read" in caplog.text


def test_read_text_file__invalid_utf8__replaces_bytes(tmp_path: Path) -> None:
    """Replace the bytes that are not UTF-8, as before."""
    path = tmp_path / "a.txt"
    path.write_bytes(b"caf\xe9")

    assert read_text_file(path) == "caf�"


def test_file_readers__supported_extensions__include_pdf_and_text_formats() -> None:
    """Read the text formats and PDF."""
    assert set(FILE_READERS) == {".txt", ".md", ".csv", ".pdf"}
