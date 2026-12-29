import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

from ostra.documents.document import Document
from ostra.documents.document_record import DocumentRecord
from ostra.documents.document_source import DocumentSource
from ostra.documents.file_readers import FILE_READERS

logger = logging.getLogger(__name__)

SOURCE_NAME = "filesystem"
"""Source name of the documents that this source reads from files."""


def is_supported_file(file_path: Path) -> bool:
    """Check whether a path is a file with an extension that ostra reads.

    Args:
        file_path: Path to check.

    Returns:
        True when the path is a file and its extension has a reader, ignoring case.
    """
    return file_path.is_file() and file_path.suffix.lower() in FILE_READERS


class FileSystemSource(DocumentSource):
    """Offer the text and PDF files of folders, and single files, as documents.

    The document ID of a file is its path.
    """

    def __init__(
        self,
        directories: list[Path],
        recursive: bool = False,
        owns_all_files: bool = False,
        files: Sequence[Path] = (),
    ) -> None:
        """Set the folders and the single files to read.

        Args:
            directories: The folders to read.
            recursive: Read the files in the subfolders too.
            owns_all_files: Own every stored file, also the files outside the folders. Set it when the folders are
                the configured folders, so that the files of a folder removed from the settings are removed.
                Leave it off when the folders are given for one run, so that the files of other folders stay.
            files: Single files to read after the folders. A file that a folder already offers is read once.
        """
        self._directories = directories
        self._recursive = recursive
        self._owns_all_files = owns_all_files
        self._files = list(files)

    @property
    def directories(self) -> list[Path]:
        """Return the folders that the source reads."""
        return self._directories

    @property
    def files(self) -> list[Path]:
        """Return the single files that the source reads besides the folders."""
        return self._files

    def stream_documents(self) -> Iterator[Document]:
        """Yield each supported file of the folders, then each single file, as one document.

        Find only the top level of each folder, or every subfolder too when the source is recursive. A recursive
        scan skips hidden subfolders, such as .git. Yield the files of each folder in sorted path order. Skip a
        folder or a single file that does not exist and log a warning.
        Read a text file as UTF-8 and replace bytes that cannot be decoded. Read the text layer of a PDF file, and
        skip a PDF that cannot be read or has no text.

        Yields:
            One document for each file with text.
        """
        self._warn_about_missing_paths()
        for file_path in self._supported_files():
            document = _read_document(file_path)
            if document is not None:
                yield document

    def file_paths(self) -> list[Path]:
        """List the files that stream_documents would read, without reading them.

        Returns:
            The supported files in the folders that exist and the single files that exist, in the order
            stream_documents reads them. A PDF that turns out to have no text is listed too.
        """
        return list(self._supported_files())

    def covers(self, file_path: Path) -> bool:
        """Check whether a folder of the source already offers a file, so that it needs no entry of its own.

        Args:
            file_path: The absolute path of the file.

        Returns:
            True when the file is at the top level of a folder, or, for a recursive source, in a subfolder that is not
            hidden.
        """
        return any(self._folder_covers(directory, file_path) for directory in self._directories)

    def owns(self, document: DocumentRecord) -> bool:
        """Decide whether the source is responsible for a stored file.

        A file under a folder of the source that does not exist is never owned. The folder can be on a drive that
        is not connected, and its files must not be removed because of that. The same goes for a single file whose
        folder does not exist.

        Args:
            document: The ID, source and title of a stored document.

        Returns:
            True for a file under an existing folder of the source, and for a single file of the source in an existing
            folder. True for any other file when the source owns all files. False for a document of another source.
        """
        if document.source != SOURCE_NAME:
            return False

        path = Path(document.document_id).absolute()
        if path in self._files:
            return path.parent.is_dir()

        for directory in self._directories:
            if path.is_relative_to(directory.absolute()):
                return directory.is_dir()

        return self._owns_all_files

    def count_documents(self) -> int | None:
        """Count the files that stream_documents would read, without reading them.

        Returns:
            The number of supported files that exist. A PDF that turns out to have no text still counts.
        """
        return len(self.file_paths())

    def _supported_files(self) -> Iterator[Path]:
        """Yield the supported files of each existing folder, then the single files, each path once."""
        seen: set[Path] = set()
        for file_path in self._candidate_paths():
            if file_path not in seen and is_supported_file(file_path):
                seen.add(file_path)
                yield file_path

    def _candidate_paths(self) -> Iterator[Path]:
        """Yield the paths of each existing folder, then the single files."""
        for directory in self._directories:
            if directory.is_dir():
                yield from self._list_paths(directory)

        yield from self._files

    def _warn_about_missing_paths(self) -> None:
        """Log a warning for each folder and each single file that does not exist."""
        for directory in self._directories:
            if not directory.is_dir():
                logger.warning("Directory not found. Skipping it. Path=%s", directory)

        for file_path in self._files:
            if not file_path.is_file():
                logger.warning("File not found. Skipping it. Path=%s", file_path)

    def _folder_covers(self, directory: Path, file_path: Path) -> bool:
        """Check whether a scan of one folder finds a file."""
        if not self._recursive:
            return file_path.parent == directory

        return file_path.is_relative_to(directory) and not _is_in_hidden_folder(file_path, directory)

    def _list_paths(self, directory: Path) -> list[Path]:
        """List the paths in a folder in sorted order.

        Args:
            directory: Folder to list.

        Returns:
            The paths at the top level of the folder, or the paths in every subfolder that is not hidden when the
            source is recursive.
        """
        if not self._recursive:
            return sorted(directory.iterdir())
        return sorted(path for path in directory.rglob("*") if not _is_in_hidden_folder(path, directory))


def _read_document(file_path: Path) -> Document | None:
    """Read one file into a document with the reader of its extension.

    Args:
        file_path: Location of the file to read.

    Returns:
        The document with the full text of the file, or None when the reader skips the file.
    """
    text = FILE_READERS[file_path.suffix.lower()](file_path)
    if text is None:
        return None

    return Document(source=SOURCE_NAME, document_id=str(file_path), title=file_path.name, text=text)


def _is_in_hidden_folder(path: Path, directory: Path) -> bool:
    """Check whether a path lies inside a hidden subfolder of a folder.

    Args:
        path: Path inside the folder.
        directory: The folder that was scanned.

    Returns:
        True when a subfolder between the folder and the path has a name that starts with a dot.
    """
    return any(part.startswith(".") for part in path.relative_to(directory).parts[:-1])
