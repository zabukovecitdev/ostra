import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ostra.config.app_config import AppConfig
from ostra.documents.file_system_source import FileSystemSource
from ostra.embedding.embedding_model_factory import ollama_base_url
from ostra.embedding.embedding_model_registry import get_model_spec
from ostra.embedding.embedding_provider_name import EmbeddingProviderName
from ostra.embedding.providers.ollama_check import OllamaStatus, check_ollama
from ostra.index.collection_statistics import CollectionStatistics
from ostra.index.sqlite.model_database_path import model_database_paths
from ostra.index.sqlite.sqlite_index_statistics import read_documents, read_index_statistics

DATABASE_FILE_SUFFIXES = ("", "-wal", "-shm")
"""The files of a SQLite database in write-ahead logging mode: the database, its log and its shared memory."""

OllamaChecker = Callable[[str, str], OllamaStatus]
"""Asks the Ollama server at an address whether it runs and whether it has a model."""


@dataclass(frozen=True)
class IndexStatus:
    """Describe the databases of the embedding models and the index in each.

    Attributes:
        database_path: The configured database path. The database file of each model is next to it.
        database_bytes: The size of the model databases and their log files, or None when no model has a database
            yet.
        indexes: The statistics of each collection.
        error: Why a database could not be read, or None.
    """

    database_path: Path
    database_bytes: int | None
    indexes: list[CollectionStatistics]
    error: str | None = None


@dataclass(frozen=True)
class OllamaConnection:
    """Describe the Ollama server and its answer.

    Attributes:
        base_url: The address of the server, from the config file, OLLAMA_BASE_URL or the local default.
        model: The Ollama name of the model that the server must have, or None when the model does not run on
            Ollama.
        status: Whether the server answered and whether it has the model, or None when the model does not run on
            Ollama and the server was not asked.
    """

    base_url: str
    model: str | None
    status: OllamaStatus | None


@dataclass(frozen=True)
class AppStatus:
    """Give an overview of the settings, the index and the Ollama connection.

    Attributes:
        config_path: The config file.
        config_exists: Whether the config file exists. Without it, the default settings apply.
        embedding_model: The model that index and search use.
        folders: The configured folders.
        files: The configured single files.
        recursive: Whether the subfolders are indexed too.
        index: The database and the index of each model.
        ollama: The Ollama server and whether it answers.
        coverage: How the files in the folders compare with the index of the current model, or None when that
            index cannot be read or does not exist.
    """

    config_path: Path
    config_exists: bool
    embedding_model: str
    folders: list[PathStatus]
    files: list[PathStatus]
    recursive: bool
    index: IndexStatus
    ollama: OllamaConnection
    coverage: FolderCoverage | None


@dataclass(frozen=True)
class FolderCoverage:
    """Compare the files in the configured folders with the files in the index of the current model.

    The files are compared by path, without reading them, so a file that changed since it was indexed is not
    noticed.

    Attributes:
        files_in_folders: The supported files in the folders.
        indexed: How many of them have chunks in the index.
        not_indexed: How many of them have no chunks: new files, or files that ostra skips, such as scanned PDFs.
        gone: The indexed files that are no longer in the folders and that the next ostra index removes. A file under
            a folder that is not found, such as a drive that is not connected, is kept and not counted.
    """

    files_in_folders: int
    indexed: int
    not_indexed: int
    gone: int


@dataclass(frozen=True)
class PathStatus:
    """Hold a configured folder or file and whether it exists.

    Attributes:
        path: The configured folder or file.
        exists: Whether the folder or file exists. A missing folder can be on a drive that is not connected.
    """

    path: Path
    exists: bool


def collect_status(
    config: AppConfig, config_path: Path, model_id: str | None = None, check: OllamaChecker = check_ollama
) -> AppStatus:
    """Collect the overview of the settings, the index and the Ollama connection, without changing anything.

    Args:
        config: The application settings.
        config_path: The config file that the settings come from.
        model_id: The model to report on. None means the model of the config file.
        check: Asks the Ollama server whether it runs. Tests pass a fake.

    Returns:
        The overview.
    """
    model = model_id or config.embedding_model
    index = _index_status(config.database_path)
    return AppStatus(
        config_path=config_path,
        config_exists=config_path.is_file(),
        embedding_model=model,
        folders=[PathStatus(path=folder, exists=folder.is_dir()) for folder in config.directories],
        files=[PathStatus(path=file, exists=file.is_file()) for file in config.files],
        recursive=config.recursive,
        index=index,
        ollama=_ollama_connection(config, model, check),
        coverage=_coverage(config, model, index),
    )


def _index_status(database_path: Path) -> IndexStatus:
    """Read the size and the statistics of the model databases, when any exists.

    A database that cannot be read is reported with the error.

    Args:
        database_path: The configured database path.

    Returns:
        The index status, with the error when a database cannot be read.
    """
    paths = model_database_paths(database_path)
    if not paths:
        return IndexStatus(database_path=database_path, database_bytes=None, indexes=[])

    size = sum(_database_bytes(path) for path in paths)
    try:
        indexes = read_index_statistics(database_path)
    except sqlite3.Error as error:
        return IndexStatus(database_path=database_path, database_bytes=size, indexes=[], error=str(error))

    return IndexStatus(database_path=database_path, database_bytes=size, indexes=indexes)


def _coverage(config: AppConfig, model_id: str, index: IndexStatus) -> FolderCoverage | None:
    """Compare the files in the folders with the files in the index of the current model.

    A stored file counts as gone only when ostra index would remove it, by the same rule: a file that is not on disk,
    unless it is under a configured folder that is not found, such as a drive that is not connected. Without
    configured folders and files, ostra index removes nothing.

    Args:
        config: The application settings.
        model_id: The current model.
        index: The status of the database.

    Returns:
        The comparison, or None when the index of the model cannot be read or does not exist.
    """
    if index.error is not None or model_id not in {statistics.model_id for statistics in index.indexes}:
        return None

    source = FileSystemSource(config.directories, recursive=config.recursive, owns_all_files=True, files=config.files)
    try:
        stored = read_documents(index.database_path, model_id)
    except sqlite3.Error:
        return None

    on_disk = {str(path) for path in source.file_paths()}
    stored_ids = {document.document_id for document in stored}
    gone = [document for document in stored if document.document_id not in on_disk and source.owns(document)]
    return FolderCoverage(
        files_in_folders=len(on_disk),
        indexed=len(on_disk & stored_ids),
        not_indexed=len(on_disk - stored_ids),
        gone=len(gone) if config.directories or config.files else 0,
    )


def _ollama_connection(config: AppConfig, model_id: str, check: OllamaChecker) -> OllamaConnection:
    """Ask the Ollama server whether it runs and has the model, when the model runs on Ollama.

    A model that runs in the ostra process does not need the server, so the server is not asked, and an address
    that does not answer cannot slow the status down.

    Args:
        config: The application settings.
        model_id: The model to report on.
        check: Asks the Ollama server whether it runs.

    Returns:
        The address, the model the server must have and the answer, which is None when the server was not asked.
    """
    spec = get_model_spec(model_id)
    base_url = ollama_base_url(config)
    if spec.provider is not EmbeddingProviderName.OLLAMA:
        return OllamaConnection(base_url=base_url, model=None, status=None)

    model = spec.provider_model
    return OllamaConnection(base_url=base_url, model=model, status=check(base_url, model))


def _database_bytes(database_path: Path) -> int:
    """Add up the sizes of the database and its write-ahead log files.

    SQLite removes the log files when the last connection closes, so a file that disappears while it is read counts
    as 0 bytes.
    """
    size = 0
    for suffix in DATABASE_FILE_SUFFIXES:
        try:
            size += database_path.with_name(database_path.name + suffix).stat().st_size
        except OSError:
            continue

    return size
