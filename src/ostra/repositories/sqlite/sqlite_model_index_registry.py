import sqlite3

from ostra.errors.model_index_mismatch_error import ModelIndexMismatchError
from ostra.errors.model_not_indexed_error import ModelNotIndexedError
from ostra.models.embedding_model_spec import EmbeddingModelSpec
from ostra.repositories.sqlite.sqlite_database import SqliteDatabase
from ostra.repositories.sqlite.sqlite_model_index import BINARY_EMBEDDING_COLUMN, SqliteModelIndex
from ostra.repositories.sqlite.table_name import checked_table_name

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
        version, and rebuilds a vector table from an earlier version with a binary column. The index of the first
        model has no fingerprint until a call with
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
            _add_binary_column(connection, checked_table_name(vectors_table), spec.dimensions)

        return SqliteModelIndex(
            connection,
            model_id=spec.model_id,
            dimensions=spec.dimensions,
            chunks_table=checked_table_name(chunks_table),
            vectors_table=checked_table_name(vectors_table),
            binary_column=_has_binary_column(connection, checked_table_name(vectors_table)),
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
            connection.execute(_create_vectors_table_sql(vectors_table, spec.dimensions))
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

        return model_index_id, spec.dimensions, spec.fingerprint, chunks_table, vectors_table


def _has_binary_column(connection: sqlite3.Connection, vectors_table: str) -> bool:
    """Check whether a vector table has the binary column.

    Args:
        connection: An open connection.
        vectors_table: The checked name of the vector table.

    Returns:
        True when the table has the column.
    """
    columns = {row[1] for row in connection.execute(f"PRAGMA table_info({vectors_table})")}
    return BINARY_EMBEDDING_COLUMN in columns


def _create_vectors_table_sql(vectors_table: str, dimensions: int) -> str:
    """Return the statement that creates the vec0 vector table of a model.

    The table has a float column for the vector, compared by cosine distance. When the dimensions are a multiple
    of 8, it also has a bit column for the binary quantized vector, one bit for each dimension, which a KNN query
    ranks by Hamming distance. sqlite-vec packs eight dimensions into a byte, so other dimensions get no bit column.

    Args:
        vectors_table: The checked name of the vector table.
        dimensions: The dimensions of the model.

    Returns:
        The SQL of the CREATE VIRTUAL TABLE statement.
    """
    columns = f"embedding float[{int(dimensions)}] distance_metric=cosine"
    if dimensions % 8 == 0:
        columns += f", {BINARY_EMBEDDING_COLUMN} bit[{int(dimensions)}]"

    return f"CREATE VIRTUAL TABLE {vectors_table} USING vec0({columns})"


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


def _add_binary_column(connection: sqlite3.Connection, vectors_table: str, dimensions: int) -> None:
    """Rebuild a vector table from an earlier version with the binary column, and keep its vectors.

    A vec0 table cannot get a new column, so the vectors are copied to a temporary table, the vector table is
    dropped and created again with the same name, and the vectors are copied back with their binary quantized
    copy. This runs in one write transaction, so a failure leaves the old table as it was and two processes cannot
    both rebuild it.

    Args:
        connection: An open connection.
        vectors_table: The checked name of the vector table.
        dimensions: The dimensions of the model.
    """
    if dimensions % 8 != 0 or _has_binary_column(connection, vectors_table):
        return

    connection.execute("BEGIN IMMEDIATE")
    try:
        if _has_binary_column(connection, vectors_table):
            connection.rollback()
            return

        connection.execute(
            f"CREATE TEMP TABLE rebuilt_vectors AS SELECT rowid AS chunk_id, embedding FROM {vectors_table}"
        )
        connection.execute(f"DROP TABLE {vectors_table}")
        connection.execute(_create_vectors_table_sql(vectors_table, dimensions))
        connection.execute(
            f"INSERT INTO {vectors_table} (rowid, embedding, {BINARY_EMBEDDING_COLUMN}) "
            "SELECT chunk_id, embedding, vec_quantize_binary(embedding) FROM rebuilt_vectors"
        )
        connection.execute("DROP TABLE temp.rebuilt_vectors")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
