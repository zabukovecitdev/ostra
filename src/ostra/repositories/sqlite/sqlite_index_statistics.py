import sqlite3
from contextlib import closing
from pathlib import Path

from ostra.models.model_index_statistics import ModelIndexStatistics
from ostra.repositories.sqlite.table_name import checked_table_name


def read_index_statistics(database_path: Path) -> list[ModelIndexStatistics]:
    """Count the files and chunks of the index of each embedding model, without changing the database.

    The database is opened read-only, so that reading the statistics never creates or migrates it.

    Args:
        database_path: The SQLite database file. It must exist.

    Returns:
        The statistics of each model index, in the order the indexes were created.

    Raises:
        sqlite3.Error: When the database cannot be read, for example because an older version wrote it and
            ostra index has not updated it yet.
    """
    uri = f"{database_path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute("SELECT model_id, chunks_table FROM model_indexes ORDER BY model_index_id").fetchall()
        return [_model_index_statistics(connection, model_id, chunks_table) for model_id, chunks_table in rows]


def _model_index_statistics(connection: sqlite3.Connection, model_id: str, chunks_table: str) -> ModelIndexStatistics:
    """Count the files and chunks in the chunk table of one model index.

    Args:
        connection: A read-only connection.
        model_id: The embedding model of the index.
        chunks_table: The chunk table of the index.

    Returns:
        The statistics of the index.
    """
    table = checked_table_name(chunks_table)
    files, chunks, last_indexed = connection.execute(
        f"SELECT COUNT(DISTINCT document_id), COUNT(*), MAX(processed_at) FROM {table}"
    ).fetchone()
    return ModelIndexStatistics(model_id=model_id, files=files, chunks=chunks, last_indexed=last_indexed)
