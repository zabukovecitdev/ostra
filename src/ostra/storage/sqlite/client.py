import logging
import os
import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Self

import sqlite_vec

from ostra.utils.owner_only import ensure_owner_only_directory, open_owner_only_file, restrict_owner_only_file

logger = logging.getLogger(__name__)

BUSY_TIMEOUT_SECONDS = 30
"""A connection waits this long for a lock that another connection holds before it fails."""


class SqliteClient:
    """Own the SQLite database file and its connection, with the sqlite-vec extension loaded.

    It knows how to open the database, not what is in it: the queries are in the repository.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._connection: sqlite3.Connection | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the open connection. Do nothing when no connection is open."""
        if self._connection is None:
            return

        self._connection.close()
        self._connection = None

    def connect(self) -> sqlite3.Connection:
        """Open a connection with the sqlite-vec extension loaded.

        Reuse the open connection when one exists. Disable extension loading again after the load.
        Turn on write-ahead logging, so one process can read while another process writes.

        Returns:
            An open connection with the sqlite-vec functions available.
        """
        if self._connection is None:
            connection = sqlite3.connect(self._path, timeout=BUSY_TIMEOUT_SECONDS)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.enable_load_extension(True)
            sqlite_vec.load(connection)
            connection.enable_load_extension(False)
            self._connection = connection

        return self._connection

    @property
    def path(self) -> Path:
        """Return the location of the database file."""
        return self._path

    def ensure_database(self) -> None:
        """Create the database file when it is missing.

        Create the parent directory when it is missing. Set owner-only permissions on the directory and the file.
        Load the sqlite-vec extension when the file is created.
        """
        database_path = self._path
        ensure_owner_only_directory(database_path.parent)

        if database_path.exists():
            restrict_owner_only_file(database_path)
            return

        logger.info("Database not found. Creating it. Path=%s", database_path)
        os.close(open_owner_only_file(database_path))
        try:
            vec_version = self.connect().execute("SELECT vec_version()").fetchone()[0]
        finally:
            self.close()

        logger.info("Database created with sqlite-vec. VecVersion=%s", vec_version)


def connect_read_only(database_path: Path) -> sqlite3.Connection:
    """Open the database read-only, so that the caller cannot create, migrate or change it.

    Args:
        database_path: The SQLite database file. It must exist.

    Returns:
        A new read-only connection, without the sqlite-vec extension. The caller closes it.
    """
    return sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)
