import logging
from pathlib import Path

import pytest

from ostra.repositories.sqlite.sqlite_database import SqliteDatabase
from ostra.repositories.sqlite.sqlite_migrator import SqliteMigrator

LOGGER_NAME = "ostra.repositories.sqlite.sqlite_migrator"
"""The logger of the migrator, whose records the tests read."""


def test_migrate__new_database__creates_chunks_table_with_document_columns(tmp_path: Path) -> None:
    """Create the chunks table with the source and the title of each document in it."""
    database = SqliteDatabase(tmp_path / "ostra-model.db")
    database.ensure_database()

    SqliteMigrator(database).migrate()
    columns = database.connect().execute("PRAGMA table_info(chunks)").fetchall()
    database.close()

    assert [(column[1], column[2], column[3]) for column in columns] == [
        ("chunk_id", "INTEGER", 0),
        ("document_id", "TEXT", 1),
        ("source", "TEXT", 1),
        ("title", "TEXT", 1),
        ("digest", "TEXT", 1),
        ("chunk_text", "TEXT", 0),
        ("signature", "BLOB", 0),
        ("processed_at", "TEXT", 1),
    ]


def test_migrate__run_twice__records_each_migration_once(tmp_path: Path) -> None:
    """Record each migration once when migrate runs twice."""
    database = SqliteDatabase(tmp_path / "ostra-model.db")
    database.ensure_database()

    SqliteMigrator(database).migrate()
    SqliteMigrator(database).migrate()
    versions = database.connect().execute("SELECT version FROM schema_migrations").fetchall()
    database.close()

    assert versions == [("001_create_chunks",)]


def test_migrate__migration_logged__logs_each_applied_version(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Log the version of each migration that it applies."""
    database = SqliteDatabase(tmp_path / "ostra-model.db")
    database.ensure_database()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        SqliteMigrator(database).migrate()

    assert [record.getMessage() for record in caplog.records] == ["Applying migration. Version=001_create_chunks"]
