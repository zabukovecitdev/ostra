import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ostra.enums.embedding_provider_name import EmbeddingProviderName
from ostra.models.app_config import AppConfig
from ostra.models.embedding_model_registry import get_model_spec
from ostra.models.model_index_statistics import ModelIndexStatistics
from ostra.providers.sources.file_system_source import FileSystemSource
from ostra.repositories.sqlite.sqlite_index_statistics import read_document_ids, read_index_statistics
from ostra.services.embedding.embedding_model_factory import ollama_settings
from ostra.services.setup.ollama_check import OllamaStatus, check_ollama

DATABASE_FILE_SUFFIXES = ("", "-wal", "-shm")
"""The files of a SQLite database in write-ahead logging mode: the database, its log and its shared memory."""

OllamaChecker = Callable[[str, str], OllamaStatus]
"""Asks the Ollama server at an address whether it runs and whether it has a model."""


@dataclass(frozen=True)
class IndexStatus:
    """Describe the database and the index of each embedding model in it.

    Attributes:
        database_path: The SQLite database file.
        database_bytes: The size of the database and its log files, or None when the database does not exist yet.
        indexes: The statistics of each model index.
        error: Why the database could not be read, or None.
    """

    database_path: Path
    database_bytes: int | None
    indexes: list[ModelIndexStatistics]
    error: str | None = None


@dataclass(frozen=True)
class AppStatus:
    """Give an overview of the settings, the index and the Ollama connection.

    Attributes:
        config_path: The config file.
        embedding_model: The model that index and search use.
        folders: The configured folders.
        recursive: Whether the subfolders are indexed too.
        index: The database and the index of each model.
        ollama: The Ollama server and whether it answers.
        coverage: How the files in the folders compare with the index of the current model, or None when that
            index cannot be read or does not exist.
    """

    config_path: Path
    embedding_model: str
    folders: list[FolderStatus]
    recursive: bool
    index: IndexStatus
    ollama: OllamaConnection
    coverage: FolderCoverage | None


@dataclass(frozen=True)
class OllamaConnection:
    """Describe the Ollama server and its answer.

    Attributes:
        base_url: The address of the server, from the config file, OLLAMA_BASE_URL or the local default.
        model: The Ollama name of the model that the server must have, or None when the model does not run on
            Ollama.
        status: Whether the server answered and whether it has the model.
    """

    base_url: str
    model: str | None
    status: OllamaStatus


@dataclass(frozen=True)
class FolderCoverage:
    """Compare the files in the configured folders with the files in the index of the current model.

    The files are compared by path, without reading them, so a file that changed since it was indexed is not
    noticed.

    Attributes:
        files_in_folders: The supported files in the folders.
        indexed: How many of them have chunks in the index.
        not_indexed: How many of them have no chunks: new files, or files that ostra skips, such as scanned PDFs.
        gone: The indexed files that are no longer in the folders. The next ostra index removes them.
    """

    files_in_folders: int
    indexed: int
    not_indexed: int
    gone: int


@dataclass(frozen=True)
class FolderStatus:
    """Hold a configured folder and whether it exists."""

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
        embedding_model=model,
        folders=[FolderStatus(path=folder, exists=folder.is_dir()) for folder in config.directories],
        recursive=config.recursive,
        index=index,
        ollama=_ollama_connection(config, model, check),
        coverage=_coverage(config, model, index),
    )


def _index_status(database_path: Path) -> IndexStatus:
    """Read the size and the statistics of the database, when it exists.

    Args:
        database_path: The SQLite database file.

    Returns:
        The index status, with the error when the database cannot be read.
    """
    if not database_path.is_file():
        return IndexStatus(database_path=database_path, database_bytes=None, indexes=[])

    size = sum(path.stat().st_size for path in _database_files(database_path))
    try:
        indexes = read_index_statistics(database_path)
    except sqlite3.Error as error:
        return IndexStatus(database_path=database_path, database_bytes=size, indexes=[], error=str(error))

    return IndexStatus(database_path=database_path, database_bytes=size, indexes=indexes)


def _coverage(config: AppConfig, model_id: str, index: IndexStatus) -> FolderCoverage | None:
    """Compare the files in the folders with the files in the index of the current model.

    Args:
        config: The application settings.
        model_id: The current model.
        index: The status of the database.

    Returns:
        The comparison, or None when the index of the model cannot be read or does not exist.
    """
    if index.error is not None or model_id not in {statistics.model_id for statistics in index.indexes}:
        return None

    on_disk = {str(path) for path in FileSystemSource(config.directories, recursive=config.recursive).file_paths()}
    stored = read_document_ids(index.database_path, model_id)
    return FolderCoverage(
        files_in_folders=len(on_disk),
        indexed=len(on_disk & stored),
        not_indexed=len(on_disk - stored),
        gone=len(stored - on_disk),
    )


def _ollama_connection(config: AppConfig, model_id: str, check: OllamaChecker) -> OllamaConnection:
    """Ask the Ollama server whether it runs and, for an Ollama model, whether it has the model.

    Args:
        config: The application settings.
        model_id: The model to report on.
        check: Asks the Ollama server whether it runs.

    Returns:
        The address, the model the server must have and the answer.
    """
    spec = get_model_spec(model_id)
    model = spec.provider_model if spec.provider is EmbeddingProviderName.OLLAMA else None
    base_url = ollama_settings(config).base_url
    return OllamaConnection(base_url=base_url, model=model, status=check(base_url, model or ""))


def _database_files(database_path: Path) -> list[Path]:
    """List the files of the database that exist: the database and its write-ahead log files."""
    candidates = [database_path.with_name(database_path.name + suffix) for suffix in DATABASE_FILE_SUFFIXES]
    return [path for path in candidates if path.is_file()]
