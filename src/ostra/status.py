import sqlite3
from collections.abc import Callable
from pathlib import Path

from ostra.config.app_config import AppConfig
from ostra.embedding.catalog import get_model_spec
from ostra.embedding.factory import ollama_base_url
from ostra.embedding.providers.ollama_check import check_ollama
from ostra.ingestion.sources.file_system_source import FileSystemSource
from ostra.storage.sqlite.repository import read_documents, read_index_statistics
from ostra.types.embedding import EmbeddingProviderName, OllamaStatus
from ostra.types.status import AppStatus, FolderCoverage, FolderStatus, IndexStatus, OllamaConnection

DATABASE_FILE_SUFFIXES = ("", "-wal", "-shm")
"""The files of a SQLite database in write-ahead logging mode: the database, its log and its shared memory."""

OllamaChecker = Callable[[str, str], OllamaStatus]
"""Asks the Ollama server at an address whether it runs and whether it has a model."""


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
        folders=[FolderStatus(path=folder, exists=folder.is_dir()) for folder in config.directories],
        recursive=config.recursive,
        index=index,
        ollama=_ollama_connection(config, model, check),
        coverage=_coverage(config, model, index),
    )


def _index_status(database_path: Path) -> IndexStatus:
    """Read the size and the statistics of the database, when it exists.

    A database that cannot be read, or whose registry names an invalid table, is reported with the error.

    Args:
        database_path: The SQLite database file.

    Returns:
        The index status, with the error when the database cannot be read.
    """
    if not database_path.is_file():
        return IndexStatus(database_path=database_path, database_bytes=None, indexes=[])

    size = _database_bytes(database_path)
    try:
        indexes = read_index_statistics(database_path)
    except (sqlite3.Error, ValueError) as error:
        return IndexStatus(database_path=database_path, database_bytes=size, indexes=[], error=str(error))

    return IndexStatus(database_path=database_path, database_bytes=size, indexes=indexes)


def _coverage(config: AppConfig, model_id: str, index: IndexStatus) -> FolderCoverage | None:
    """Compare the files in the folders with the files in the index of the current model.

    A stored file counts as gone only when ostra index would remove it, by the same rule: a file that is not on disk,
    unless it is under a configured folder that is not found, such as a drive that is not connected. Without
    configured folders, ostra index removes nothing.

    Args:
        config: The application settings.
        model_id: The current model.
        index: The status of the database.

    Returns:
        The comparison, or None when the index of the model cannot be read or does not exist.
    """
    if index.error is not None or model_id not in {statistics.model_id for statistics in index.indexes}:
        return None

    source = FileSystemSource(config.directories, recursive=config.recursive, owns_all_files=True)
    try:
        stored = read_documents(index.database_path, model_id)
    except sqlite3.Error, ValueError:
        return None

    on_disk = {str(path) for path in source.file_paths()}
    stored_ids = {document.document_id for document in stored}
    gone = [document for document in stored if document.document_id not in on_disk and source.owns(document)]
    return FolderCoverage(
        files_in_folders=len(on_disk),
        indexed=len(on_disk & stored_ids),
        not_indexed=len(on_disk - stored_ids),
        gone=len(gone) if config.directories else 0,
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
