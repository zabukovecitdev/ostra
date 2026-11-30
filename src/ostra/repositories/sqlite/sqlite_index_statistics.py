import sqlite3
from contextlib import closing
from pathlib import Path

from ostra.models.document_record import DocumentRecord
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
        ValueError: When the registry names a chunk table that is not a plain identifier.
    """
    with closing(_connect_read_only(database_path)) as connection:
        rows = connection.execute("SELECT model_id, chunks_table FROM model_indexes ORDER BY model_index_id").fetchall()
        return [_model_index_statistics(connection, model_id, chunks_table) for model_id, chunks_table in rows]


def read_documents(database_path: Path, model_id: str) -> list[DocumentRecord]:
    """Return the documents with at least one chunk in the index of a model, without changing the database.

    A document without a row in the documents table gets its ID as its title and an empty source, as in the index.

    Args:
        database_path: The SQLite database file. It must exist.
        model_id: The embedding model of the index.

    Returns:
        The documents, whose IDs are the file paths for files. Empty when the model has no index.

    Raises:
        sqlite3.Error: When the database cannot be read.
        ValueError: When the registry names a chunk table that is not a plain identifier.
    """
    with closing(_connect_read_only(database_path)) as connection:
        row = connection.execute("SELECT chunks_table FROM model_indexes WHERE model_id = ?", (model_id,)).fetchone()
        if row is None:
            return []

        table = checked_table_name(row[0])
        rows = connection.execute(
            f"SELECT c.document_id, COALESCE(d.source, ''), COALESCE(d.title, c.document_id) "
            f"FROM (SELECT DISTINCT document_id FROM {table}) c "
            "LEFT JOIN documents d ON d.document_id = c.document_id"
        ).fetchall()
        return [DocumentRecord(document_id=row[0], source=row[1], title=row[2]) for row in rows]


def _connect_read_only(database_path: Path) -> sqlite3.Connection:
    """Open the database read-only, so that the caller cannot create or change it."""
    return sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)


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
