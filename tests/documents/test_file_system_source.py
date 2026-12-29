import inspect
import logging
from pathlib import Path

import pytest
from pdf_factory import make_pdf

from ostra.documents.document_record import DocumentRecord
from ostra.documents.file_system_source import SOURCE_NAME, FileSystemSource


def read_texts(source: FileSystemSource) -> list[str]:
    """Return the text of every document that the source offers, in order."""
    return [document.text for document in source.stream_documents()]


def stored(path: Path, source: str = SOURCE_NAME) -> DocumentRecord:
    """Describe a stored file."""
    return DocumentRecord(document_id=str(path), source=source, title=path.name)


def test_stream_documents__directory_with_files__yields_text_files_in_sorted_order(tmp_path: Path) -> None:
    """Yield the text files of a directory in sorted path order."""
    (tmp_path / "b.txt").write_text("second\n")
    (tmp_path / "a.txt").write_text("first\n")

    documents = list(FileSystemSource(directories=[tmp_path]).stream_documents())

    assert [document.document_id for document in documents] == [str(tmp_path / "a.txt"), str(tmp_path / "b.txt")]


def test_stream_documents__file__fills_every_field_of_the_document(tmp_path: Path) -> None:
    """Use the path as document ID, the file name as title and the text of the file."""
    file_path = tmp_path / "a.txt"
    file_path.write_text("first\nsecond line\n")

    document = next(FileSystemSource(directories=[tmp_path]).stream_documents())

    assert document.source == SOURCE_NAME
    assert document.document_id == str(file_path)
    assert document.title == "a.txt"
    assert document.text == "first\nsecond line\n"


def test_stream_documents__nested_directory__skips_files_in_subdirectories(tmp_path: Path) -> None:
    """Skip files in subdirectories and find only the top level of each directory."""
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "note.md").write_text("nested line\n")
    (tmp_path / "top.md").write_text("top line\n")

    assert read_texts(FileSystemSource(directories=[tmp_path])) == ["top line\n"]


def test_stream_documents__several_directories__yields_files_in_directory_order(tmp_path: Path) -> None:
    """Yield the files of the first directory before the files of the second directory."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "a.txt").write_text("from first\n")
    (second / "b.txt").write_text("from second\n")

    assert read_texts(FileSystemSource(directories=[first, second])) == ["from first\n", "from second\n"]


def test_stream_documents__directory_missing__skips_it_and_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Skip a missing directory and log a warning that names it."""
    missing = tmp_path / "missing"

    with caplog.at_level(logging.WARNING, logger="ostra.documents.file_system_source"):
        documents = list(FileSystemSource(directories=[missing]).stream_documents())

    assert documents == []
    assert [record.getMessage() for record in caplog.records] == [f"Directory not found. Skipping it. Path={missing}"]


def test_stream_documents__empty_directory__yields_nothing(tmp_path: Path) -> None:
    """Yield no documents when the directory is empty."""
    assert list(FileSystemSource(directories=[tmp_path]).stream_documents()) == []


def test_stream_documents__file_has_invalid_utf8_bytes__replaces_them_and_keeps_reading(tmp_path: Path) -> None:
    """Replace bytes that are not valid UTF-8 and keep reading the file."""
    (tmp_path / "data.txt").write_bytes(b"ok\n\xff bad\n")

    assert read_texts(FileSystemSource(directories=[tmp_path])) == ["ok\n� bad\n"]


def test_stream_documents__non_text_files__skips_them(tmp_path: Path) -> None:
    """Skip files whose extension is not a text file extension."""
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4 binary")
    (tmp_path / "photo.png").write_bytes(b"\x89PNG")

    assert list(FileSystemSource(directories=[tmp_path]).stream_documents()) == []


def test_stream_documents__csv_file__is_found(tmp_path: Path) -> None:
    """Find CSV files like other text files."""
    (tmp_path / "data.csv").write_text("name,score\nada,9\n")

    assert read_texts(FileSystemSource(directories=[tmp_path])) == ["name,score\nada,9\n"]


def test_stream_documents__uppercase_text_extension__is_found(tmp_path: Path) -> None:
    """Find files whose text file extension is in uppercase."""
    (tmp_path / "NOTES.TXT").write_text("loud line\n")

    assert read_texts(FileSystemSource(directories=[tmp_path])) == ["loud line\n"]


def test_stream_documents__called__returns_generator(tmp_path: Path) -> None:
    """Return a generator so that files are read one at a time."""
    assert inspect.isgenerator(FileSystemSource(directories=[tmp_path]).stream_documents())


def test_stream_documents__recursive__yields_files_in_subdirectories_in_sorted_order(tmp_path: Path) -> None:
    """Find the files of every subdirectory when the source is recursive."""
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "deep").mkdir()
    (tmp_path / "b" / "deep" / "c.md").write_text("deep line\n")
    (tmp_path / "b" / "b.md").write_text("nested line\n")
    (tmp_path / "a.md").write_text("top line\n")

    documents = list(FileSystemSource(directories=[tmp_path], recursive=True).stream_documents())

    assert [document.document_id for document in documents] == [
        str(tmp_path / "a.md"),
        str(tmp_path / "b" / "b.md"),
        str(tmp_path / "b" / "deep" / "c.md"),
    ]


def test_stream_documents__recursive_with_hidden_directory__skips_its_files(tmp_path: Path) -> None:
    """Skip the files inside hidden subdirectories, such as .git, when the source is recursive."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "notes.txt").write_text("hidden line\n")
    (tmp_path / "note.md").write_text("visible line\n")

    assert read_texts(FileSystemSource(directories=[tmp_path], recursive=True)) == ["visible line\n"]


def test_stream_documents__recursive_inside_hidden_parent__still_finds_files(tmp_path: Path) -> None:
    """Check only the subdirectories below the scanned directory, not the directory's own path."""
    root = tmp_path / ".notes"
    root.mkdir()
    (root / "note.md").write_text("line\n")

    assert read_texts(FileSystemSource(directories=[root], recursive=True)) == ["line\n"]


def test_count_documents__recursive_and_missing_directory__counts_text_files_without_reading_them(
    tmp_path: Path,
) -> None:
    """Count the text files of the existing folders, including subfolders when the source is recursive."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.md").write_text("a\n")
    (tmp_path / "sub" / "b.txt").write_text("b\n")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    assert FileSystemSource(directories=[tmp_path, tmp_path / "missing"]).count_documents() == 1
    assert FileSystemSource(directories=[tmp_path], recursive=True).count_documents() == 2


def test_stream_documents__pdf_file__yields_its_text(tmp_path: Path) -> None:
    """Read a PDF file as a document with the text of its pages."""
    (tmp_path / "report.PDF").write_bytes(make_pdf(["Quarterly results", "Outlook"]))

    (document,) = FileSystemSource([tmp_path]).stream_documents()

    assert (document.title, document.text) == ("report.PDF", "Quarterly results\n\nOutlook")
    assert document.document_id == str(tmp_path / "report.PDF")


def test_stream_documents__unreadable_pdf__skips_it_and_reads_the_rest(tmp_path: Path) -> None:
    """Skip a damaged PDF and a PDF without text, and keep reading the other files."""
    (tmp_path / "a_broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "b_scan.pdf").write_bytes(make_pdf([""]))
    (tmp_path / "c_notes.txt").write_text("plain notes")

    documents = list(FileSystemSource([tmp_path]).stream_documents())

    assert [document.title for document in documents] == ["c_notes.txt"]


def test_count_documents__pdf_files__are_counted(tmp_path: Path) -> None:
    """Count PDF files together with the text files, and leave out other files."""
    (tmp_path / "a.pdf").write_bytes(make_pdf(["text"]))
    (tmp_path / "b.md").write_text("notes")
    (tmp_path / "c.docx").write_bytes(b"not supported")

    assert FileSystemSource([tmp_path]).count_documents() == 2


def test_owns__file_under_existing_folder__returns_true(tmp_path: Path) -> None:
    """Own a file under a folder of the source, also when the file is gone."""
    assert FileSystemSource(directories=[tmp_path]).owns(stored(tmp_path / "deleted.txt"))


def test_owns__file_in_subfolder__returns_true(tmp_path: Path) -> None:
    """Own a file in a subfolder, so that a run without subfolders removes the files of an earlier recursive run."""
    assert FileSystemSource(directories=[tmp_path]).owns(stored(tmp_path / "sub" / "a.txt"))


def test_owns__file_under_missing_folder__returns_false(tmp_path: Path) -> None:
    """Never own a file under a folder that does not exist, such as a drive that is not connected."""
    missing = tmp_path / "drive"
    source = FileSystemSource(directories=[missing], owns_all_files=True)

    assert not source.owns(stored(missing / "a.txt"))


def test_owns__file_outside_folders__follows_owns_all_files(tmp_path: Path) -> None:
    """Own a file of another folder only when the source owns all files."""
    other = tmp_path / "other" / "a.txt"

    assert not FileSystemSource(directories=[tmp_path / "notes"]).owns(stored(other))
    assert FileSystemSource(directories=[tmp_path / "notes"], owns_all_files=True).owns(stored(other))


def test_owns__document_of_other_source__returns_false(tmp_path: Path) -> None:
    """Never own a document that another source stored."""
    source = FileSystemSource(directories=[tmp_path], owns_all_files=True)

    assert not source.owns(stored(tmp_path / "a.txt", source="notes"))


def test_file_paths__supported_files__lists_them_without_reading(tmp_path: Path) -> None:
    """List the supported files in reading order and leave out other files and missing folders."""
    (tmp_path / "b.txt").write_text("b")
    (tmp_path / "a.pdf").write_bytes(b"not read")
    (tmp_path / "c.docx").write_bytes(b"not supported")

    paths = FileSystemSource([tmp_path, tmp_path / "missing"]).file_paths()

    assert paths == [tmp_path / "a.pdf", tmp_path / "b.txt"]


def test_stream_documents__file_in_folder_and_in_files__is_read_once(tmp_path: Path) -> None:
    """Read the folders first and then the single files, each file once."""
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha")
    (tmp_path / "b.txt").write_text("beta")

    source = FileSystemSource([folder], files=[folder / "a.txt", tmp_path / "b.txt"])

    assert read_texts(source) == ["alpha", "beta"]
    assert source.count_documents() == 2


def test_stream_documents__single_file_missing__skips_it_and_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Skip a single file that is gone."""
    assert read_texts(FileSystemSource([], files=[tmp_path / "gone.txt"])) == []
    assert "File not found" in caplog.text


def test_owns__single_file__only_while_its_folder_exists(tmp_path: Path) -> None:
    """Own a deleted single file, but not one whose folder is gone, such as a drive that is not connected."""
    deleted, disconnected = tmp_path / "gone.txt", tmp_path / "drive" / "a.txt"
    source = FileSystemSource([], owns_all_files=True, files=[deleted, disconnected])

    assert source.owns(stored(deleted))
    assert not source.owns(stored(disconnected))


@pytest.mark.parametrize(
    ("file", "recursive", "expected"),
    [
        ("a.txt", False, True),
        ("sub/a.txt", False, False),
        ("sub/a.txt", True, True),
        (".hidden/a.txt", True, False),
        ("../a.txt", True, False),
    ],
)
def test_covers__file__follows_the_folder_scan(tmp_path: Path, file: str, recursive: bool, expected: bool) -> None:
    """Cover exactly the files that a scan of the folder finds."""
    folder = tmp_path / "folder"
    path = (folder / file).resolve()

    assert FileSystemSource([folder], recursive=recursive).covers(path) is expected
