from pathlib import Path

from ostra.config.app_config import AppConfig
from ostra.documents.document_source import DocumentSource
from ostra.documents.file_system_source import FileSystemSource


def build_sources(
    config: AppConfig,
    directories: list[Path] | None = None,
    recursive: bool | None = None,
    files: list[Path] | None = None,
) -> list[DocumentSource]:
    """Build the sources of documents to index.

    Add a new kind of source here. The indexing code takes the list and does not know the kinds.

    Args:
        config: The application settings.
        directories: Folders to index. Without folders and files, use the configured folders and files.
        recursive: Index the files in the subfolders of the folders too. None means the recursive setting of the
            config file.
        files: Single files to index. A configured file under a given folder is indexed with the folder, so that a run
            of the folder does not remove it as missing.

    Returns:
        The sources, which are the file system source of the folders and files. It owns every stored file when it reads
        the configured ones, and only the given files and the files under the given folders otherwise.
    """
    if recursive is None:
        recursive = config.recursive

    if not (directories or files):
        source = FileSystemSource(
            directories=config.directories, recursive=recursive, owns_all_files=True, files=config.files
        )
        return [source]

    folders = directories or []
    configured_files = [file for file in config.files if any(file.is_relative_to(folder) for folder in folders)]
    return [FileSystemSource(directories=folders, recursive=recursive, files=[*(files or []), *configured_files])]
