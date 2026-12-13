import logging
import sqlite3
from pathlib import Path

from ostra.repositories.sqlite.sqlite_database import SqliteDatabase

logger = logging.getLogger(__name__)

SQLITE_MIGRATIONS_DIRECTORY = Path(__file__).parent / "migrations"
"""The SQL migrations of the schema of a model database, applied in file name order."""
CREATE_SCHEMA_MIGRATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""
"""The table that records which migrations ran."""


class SqliteMigrator:
    """Apply the SQL migrations of the database schema, each one once."""

    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    def migrate(self) -> None:
        """Apply each SQLite migration that has not run yet.

        Record each applied migration in the schema_migrations table. Run each migration only once.
        Apply the migrations in file name order.
        """
        connection = self._database.connect()
        try:
            connection.execute(CREATE_SCHEMA_MIGRATIONS_TABLE_SQL)
            applied_versions = {row[0] for row in connection.execute("SELECT version FROM schema_migrations")}
            for migration_path in sorted(SQLITE_MIGRATIONS_DIRECTORY.glob("*.sql")):
                self._apply(connection, migration_path, applied_versions)
        finally:
            self._database.close()

    def _apply(self, connection: sqlite3.Connection, migration_path: Path, applied_versions: set[str]) -> None:
        """Apply one migration, unless it already ran, and record it.

        Args:
            connection: An open connection.
            migration_path: The SQL file of the migration.
            applied_versions: The versions that already ran.
        """
        version = migration_path.stem
        if version in applied_versions:
            return

        logger.info("Applying migration. Version=%s", version)
        connection.executescript(migration_path.read_text())
        connection.execute("INSERT INTO schema_migrations (version) VALUES (?)", (version,))
        connection.commit()
