import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Self

from ostra.errors.model_index_mismatch_error import ModelIndexMismatchError
from ostra.errors.model_not_indexed_error import ModelNotIndexedError
from ostra.models.embedding_model_spec import EmbeddingModelSpec
from ostra.repositories.sqlite.model_database_path import model_database_path
from ostra.repositories.sqlite.sqlite_database import SqliteDatabase
from ostra.repositories.sqlite.sqlite_index_statistics import indexed_model_ids
from ostra.repositories.sqlite.sqlite_migrator import SqliteMigrator
from ostra.repositories.sqlite.sqlite_model_index import BINARY_EMBEDDING_COLUMN, SqliteModelIndex, has_binary_column

IndexMetadata = tuple[str, int, str]
"""The row of index_metadata: the model ID, the dimensions and the fingerprint of the model of a database."""


class SqliteChunkStore:
    """Keep the chunks of each embedding model in a SQLite database file of its own, with the sqlite-vec extension.

    The file of a model sits next to the configured database path, named after the model. It holds the chunks table,
    the vectors table and one index_metadata row that names the model, its dimensions and its fingerprint.
    """

    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path
        self._databases: list[SqliteDatabase] = []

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
        """Close the connection of each model database that the store opened."""
        for database in self._databases:
            database.close()

    def model_index(self, spec: EmbeddingModelSpec, create: bool) -> SqliteModelIndex:
        """Return the index of an embedding model, and create its database first when asked.

        Only a call with `create` set creates a database or its vectors table. Every call applies the migrations
        that have not run yet.

        Args:
            spec: The embedding model.
            create: Create the database of the model when it does not exist.

        Returns:
            The index of the model.

        Raises:
            ModelNotIndexedError: When the database of the model does not exist and `create` is False.
            ModelIndexMismatchError: When the stored dimensions or fingerprint differ from the spec.
        """
        path = self.database_path(spec.model_id)
        if not create and not path.is_file():
            raise ModelNotIndexedError(spec.model_id, indexed_model_ids(self._database_path))

        database = SqliteDatabase(path)
        database.ensure_database()
        SqliteMigrator(database).migrate()
        self._databases.append(database)
        connection = database.connect()
        _check_metadata(connection, spec, create, self._database_path)
        return SqliteModelIndex(connection, model_id=spec.model_id, dimensions=spec.dimensions)

    def database_path(self, model_id: str) -> Path:
        """Return the database file of an embedding model.

        Args:
            model_id: The ID of the model.

        Returns:
            The file, which may not exist yet.
        """
        return model_database_path(self._database_path, model_id)

    @classmethod
    def open(cls, database_path: Path) -> Self:
        """Return a store for the model databases next to a configured database path.

        The database of a model is created and migrated when model_index opens it.

        Args:
            database_path: The configured database path.

        Returns:
            A store that is ready for use.
        """
        return cls(database_path)


def _check_metadata(
    connection: sqlite3.Connection, spec: EmbeddingModelSpec, create: bool, database_path: Path
) -> None:
    """Check that a database belongs to the model, and create its metadata and vectors table first when asked.

    Args:
        connection: An open connection to the database of the model.
        spec: The embedding model.
        create: Create the metadata and the vectors table when the database has none.
        database_path: The configured database path, to list the indexed models in an error.

    Raises:
        ModelNotIndexedError: When the database has no metadata and `create` is False.
        ModelIndexMismatchError: When the stored dimensions or fingerprint differ from the spec.
    """
    metadata = _read_metadata(connection)
    if metadata is None:
        if not create:
            raise ModelNotIndexedError(spec.model_id, indexed_model_ids(database_path))

        metadata = _create_index(connection, spec)

    _, stored_dimensions, stored_fingerprint = metadata
    if stored_dimensions != spec.dimensions or stored_fingerprint != spec.fingerprint:
        raise ModelIndexMismatchError(spec.model_id, stored_dimensions, spec.dimensions)


def _read_metadata(connection: sqlite3.Connection) -> IndexMetadata | None:
    """Read the metadata row of a model database.

    Args:
        connection: An open connection.

    Returns:
        The model ID, the dimensions and the fingerprint, or None when the database has no metadata yet.
    """
    return connection.execute("SELECT model_id, dimensions, fingerprint FROM index_metadata").fetchone()


def _create_index(connection: sqlite3.Connection, spec: EmbeddingModelSpec) -> IndexMetadata:
    """Store the metadata of the model and create the vectors table, in one write transaction.

    The metadata is read again after the write lock is held, so two processes cannot create the index twice.

    Args:
        connection: An open connection to the database of the model.
        spec: The embedding model.

    Returns:
        The metadata of the index.
    """
    connection.execute("BEGIN IMMEDIATE")
    try:
        metadata = _read_metadata(connection)
        if metadata is not None:
            connection.rollback()
            return metadata

        connection.execute(
            "INSERT INTO index_metadata (model_id, dimensions, fingerprint) VALUES (?, ?, ?)",
            (spec.model_id, spec.dimensions, spec.fingerprint),
        )
        connection.execute(_create_vectors_table_sql(spec.dimensions))
        connection.commit()
    except BaseException:
        connection.rollback()
        raise

    return spec.model_id, spec.dimensions, spec.fingerprint


def _create_vectors_table_sql(dimensions: int) -> str:
    """Return the statement that creates the vec0 vectors table of a model.

    The table has a float column for the vector, compared by cosine distance. When the dimensions are a multiple
    of 8, it also has a bit column for the binary quantized vector, one bit for each dimension, which a KNN query
    ranks by Hamming distance.

    Args:
        dimensions: The dimensions of the model.

    Returns:
        The SQL of the CREATE VIRTUAL TABLE statement.
    """
    columns = f"embedding float[{int(dimensions)}] distance_metric=cosine"
    if has_binary_column(dimensions):
        columns += f", {BINARY_EMBEDDING_COLUMN} bit[{int(dimensions)}]"

    return f"CREATE VIRTUAL TABLE vectors USING vec0({columns})"
