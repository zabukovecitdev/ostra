import sqlite3

from ostra.errors.model_index_mismatch_error import ModelIndexMismatchError
from ostra.errors.model_not_indexed_error import ModelNotIndexedError
from ostra.models.embedding_model_spec import EmbeddingModelSpec
from ostra.repositories.sqlite.sqlite_database import SqliteDatabase
from ostra.repositories.sqlite.sqlite_model_index import SqliteModelIndex
from ostra.repositories.sqlite.table_name import checked_table_name

BINARY_VECTORS_TABLE_PREFIX = "binary_"
"""The prefix that turns the name of a vector table into the name of its binary vector table."""

RegistryRow = tuple[int, int, str | None, str, str]
"""A row of model_indexes: the model index ID, the dimensions, the fingerprint and the two table names.

The fingerprint is None for an index that an earlier version created.
"""


class SqliteModelIndexRegistry:
    """Find, create and open the index of each embedding model in the database."""

    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    def model_index(self, spec: EmbeddingModelSpec, create: bool) -> SqliteModelIndex:
        """Return the index of an embedding model, and create it first when asked.

        A new index gets its own chunk table and its own vector table, sized for the model. Only a call with
        `create` set can change the schema. It also adds the signature column to a chunk table from an earlier
        version, and a binary vector table next to the vector table when the dimensions allow one. The tables that
        exist are never rebuilt. The index of the first model has no fingerprint until a call with
        `create` set stores it.

        Args:
            spec: The embedding model.
            create: Create the index when it does not exist.

        Returns:
            The index of the model.

        Raises:
            ModelNotIndexedError: When the index does not exist and `create` is False.
            ModelIndexMismatchError: When the stored dimensions or fingerprint differ from the spec.
        """
        connection = self._database.connect()
        row = self._find_index(connection, spec.model_id)
        if row is None:
            if not create:
                raise ModelNotIndexedError(spec.model_id, self._indexed_model_ids(connection))

            row = self._create_index(connection, spec)

        _, stored_dimensions, stored_fingerprint, chunks_table, vectors_table = row
        if stored_dimensions != spec.dimensions or stored_fingerprint not in (None, spec.fingerprint):
            raise ModelIndexMismatchError(spec.model_id, stored_dimensions, spec.dimensions)

        if stored_fingerprint is None and create:
            connection.execute(
                "UPDATE model_indexes SET fingerprint = ? WHERE model_id = ?", (spec.fingerprint, spec.model_id)
            )
            connection.commit()

        if create:
            _add_signature_column(connection, checked_table_name(chunks_table))
            _add_binary_vectors_table(connection, checked_table_name(vectors_table), spec.dimensions)

        return SqliteModelIndex(
            connection,
            model_id=spec.model_id,
            dimensions=spec.dimensions,
            chunks_table=checked_table_name(chunks_table),
            vectors_table=checked_table_name(vectors_table),
            binary_vectors_table=_existing_binary_vectors_table(connection, checked_table_name(vectors_table)),
        )

    def _find_index(self, connection: sqlite3.Connection, model_id: str) -> RegistryRow | None:
        """Read the registry row of a model.

        Args:
            connection: An open connection.
            model_id: The ID of the model.

        Returns:
            The model index ID, the dimensions, the fingerprint and the two table names. None when the model has
            no index.
        """
        return connection.execute(
            "SELECT model_index_id, dimensions, fingerprint, chunks_table, vectors_table "
            "FROM model_indexes WHERE model_id = ?",
            (model_id,),
        ).fetchone()

    def _indexed_model_ids(self, connection: sqlite3.Connection) -> list[str]:
        """List the models that have an index with at least one chunk.

        Args:
            connection: An open connection.

        Returns:
            The model IDs in the order of their creation.
        """
        model_ids = []
        for model_id, chunks_table in connection.execute(
            "SELECT model_id, chunks_table FROM model_indexes ORDER BY model_index_id"
        ).fetchall():
            if connection.execute(f"SELECT 1 FROM {checked_table_name(chunks_table)} LIMIT 1").fetchone():
                model_ids.append(model_id)

        return model_ids

    def _create_index(self, connection: sqlite3.Connection, spec: EmbeddingModelSpec) -> RegistryRow:
        """Create the chunk table and the vector table of a model in one write transaction.

        The registry is read again after the write lock is held, so two processes cannot create the same index.

        Args:
            connection: An open connection.
            spec: The embedding model.

        Returns:
            The registry row of the index.
        """
        connection.execute("BEGIN IMMEDIATE")
        try:
            row = self._find_index(connection, spec.model_id)
            if row is not None:
                connection.rollback()
                return row

            cursor = connection.execute(
                "INSERT INTO model_indexes (model_id, dimensions, fingerprint, chunks_table, vectors_table) "
                "VALUES (?, ?, ?, '', '')",
                (spec.model_id, spec.dimensions, spec.fingerprint),
            )
            model_index_id = int(cursor.lastrowid or 0)
            chunks_table = f"chunks_{model_index_id}"
            vectors_table = f"vectors_{model_index_id}"
            connection.execute(
                "UPDATE model_indexes SET chunks_table = ?, vectors_table = ? WHERE model_id = ?",
                (chunks_table, vectors_table, spec.model_id),
            )
            connection.execute(
                f"CREATE TABLE {chunks_table} ("
                "chunk_id INTEGER PRIMARY KEY, document_id TEXT NOT NULL, digest TEXT NOT NULL, chunk_text TEXT, "
                "processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, signature BLOB, UNIQUE (document_id, digest))"
            )
            connection.execute(
                f"CREATE VIRTUAL TABLE {vectors_table} USING "
                f"vec0(embedding float[{int(spec.dimensions)}] distance_metric=cosine)"
            )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

        return model_index_id, spec.dimensions, spec.fingerprint, chunks_table, vectors_table


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    """Check whether the database has a table, including a virtual table.

    Args:
        connection: An open connection.
        name: The name of the table.

    Returns:
        True when the table exists.
    """
    return (
        connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
        is not None
    )


def _add_signature_column(connection: sqlite3.Connection, chunks_table: str) -> None:
    """Add the MinHash signature column to a chunk table that does not have it.

    The chunk tables of the indexes are created at run time, so a migration file cannot change them. The chunks
    that were stored before get their signature on the next ostra index.

    Args:
        connection: An open connection.
        chunks_table: The checked name of the chunk table.
    """
    columns = {row[1] for row in connection.execute(f"PRAGMA table_info({chunks_table})")}
    if "signature" in columns:
        return

    connection.execute(f"ALTER TABLE {chunks_table} ADD COLUMN signature BLOB")
    connection.commit()


def _add_binary_vectors_table(connection: sqlite3.Connection, vectors_table: str, dimensions: int) -> None:
    """Add a binary vector table next to a vector table, and fill it from the vectors that are stored.

    The binary vector table is a vec0 table with one `bit[dimensions]` column, so a vector takes one bit for each
    dimension instead of 32. sqlite-vec quantizes each value to 1 when it is positive and to 0 otherwise, and a
    KNN query on the table ranks by Hamming distance. The vector table itself is not changed, because a vec0 table
    cannot get a new column without a rebuild. sqlite-vec packs eight dimensions into a byte, so a model whose
    dimensions are not a multiple of 8 gets no binary vector table. The table is created and filled in one write
    transaction, so two processes cannot both fill it.

    Args:
        connection: An open connection.
        vectors_table: The checked name of the vector table.
        dimensions: The dimensions of the model.
    """
    if dimensions % 8 != 0:
        return

    binary_table = BINARY_VECTORS_TABLE_PREFIX + vectors_table
    connection.execute("BEGIN IMMEDIATE")
    try:
        if _table_exists(connection, binary_table):
            connection.rollback()
            return

        connection.execute(f"CREATE VIRTUAL TABLE {binary_table} USING vec0(embedding bit[{int(dimensions)}])")
        connection.execute(
            f"INSERT INTO {binary_table} (rowid, embedding) "
            f"SELECT rowid, vec_quantize_binary(embedding) FROM {vectors_table}"
        )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


def _existing_binary_vectors_table(connection: sqlite3.Connection, vectors_table: str) -> str | None:
    """Return the name of the binary vector table of a vector table, when the table exists.

    Args:
        connection: An open connection.
        vectors_table: The checked name of the vector table.

    Returns:
        The name of the binary vector table, or None when the index has none.
    """
    binary_table = BINARY_VECTORS_TABLE_PREFIX + vectors_table
    return binary_table if _table_exists(connection, binary_table) else None
