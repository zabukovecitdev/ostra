import sqlite3
from contextlib import closing
from pathlib import Path

from ostra.documents.document_record import DocumentRecord
from ostra.index.model_index_statistics import ModelIndexStatistics
from ostra.index.sqlite.model_database_path import model_database_path, model_database_paths


def read_index_statistics(database_path: Path) -> list[ModelIndexStatistics]:
    """Count the files and chunks in the database of each embedding model, without changing the databases.

    Each database is opened read-only, so that reading the statistics never creates or migrates it. A file next to
    the database path that names no model, such as one that was never fully created, is left out.

    Args:
        database_path: The configured database path, next to which the model databases are.

    Returns:
        The statistics of each model database, in the order of the file names.

    Raises:
        sqlite3.Error: When a database cannot be read.
    """
    statistics = [_model_index_statistics(path) for path in model_database_paths(database_path)]
    return [entry for entry in statistics if entry is not None]


def indexed_model_ids(database_path: Path) -> list[str]:
    """List the models whose database has at least one chunk.

    A database that cannot be read is left out.

    Args:
        database_path: The configured database path.

    Returns:
        The model IDs, in the order of the file names.
    """
    indexed = []
    for path in model_database_paths(database_path):
        try:
            statistics = _model_index_statistics(path)
        except sqlite3.Error:
            continue

        if statistics is not None and statistics.chunks:
            indexed.append(statistics.model_id)

    return indexed


def indexed_file_counts(database_path: Path) -> dict[str, int]:
    """Count the files that the database of each model holds, without changing the databases.

    A database that cannot be read is left out, so that a broken file does not stop the setup that shows the counts.

    Args:
        database_path: The configured database path.

    Returns:
        The number of files with at least one chunk, by model ID.
    """
    counts = {}
    for path in model_database_paths(database_path):
        try:
            statistics = _model_index_statistics(path)
        except sqlite3.Error:
            continue

        if statistics is not None:
            counts[statistics.model_id] = statistics.files

    return counts


def read_documents(database_path: Path, model_id: str) -> list[DocumentRecord]:
    """Return the documents with at least one chunk in the database of a model, without changing it.

    Args:
        database_path: The configured database path.
        model_id: The embedding model of the index.

    Returns:
        The documents, whose IDs are the file paths for files. Empty when the model has no database.

    Raises:
        sqlite3.Error: When the database cannot be read.
    """
    path = model_database_path(database_path, model_id)
    if not path.is_file():
        return []

    with closing(_connect_read_only(path)) as connection:
        rows = connection.execute("SELECT document_id, source, title FROM chunks GROUP BY document_id").fetchall()
        return [DocumentRecord(document_id=row[0], source=row[1], title=row[2]) for row in rows]


def _model_index_statistics(path: Path) -> ModelIndexStatistics | None:
    """Count the files and chunks in the database of one model.

    Args:
        path: The database file of the model.

    Returns:
        The statistics of the index, or None when the file names no model.

    Raises:
        sqlite3.Error: When the database cannot be read.
    """
    with closing(_connect_read_only(path)) as connection:
        has_metadata = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'index_metadata'"
        ).fetchone()
        row = connection.execute("SELECT model_id FROM index_metadata").fetchone() if has_metadata else None
        if row is None:
            return None

        files, chunks, last_indexed = connection.execute(
            "SELECT COUNT(DISTINCT document_id), COUNT(*), MAX(processed_at) FROM chunks"
        ).fetchone()

    return ModelIndexStatistics(model_id=row[0], files=files, chunks=chunks, last_indexed=last_indexed)


def _connect_read_only(database_path: Path) -> sqlite3.Connection:
    """Open a database read-only, so that the caller cannot create or change it."""
    return sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)
