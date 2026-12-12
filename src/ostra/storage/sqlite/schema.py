import re
import sqlite3

BINARY_EMBEDDING_COLUMN = "embedding_binary"
"""The bit column of a vector table that keeps the binary quantized vector of each chunk."""


def checked_table_name(name: str) -> str:
    """Check that a table name from the registry is a plain identifier, so that it is safe in SQL text.

    Args:
        name: The table name read from the database.

    Returns:
        The same name.

    Raises:
        ValueError: When the name is not a plain identifier.
    """
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Table name is not a plain identifier. Name={name}")

    return name


def create_index_tables(connection: sqlite3.Connection, chunks_table: str, vectors_table: str, dimensions: int) -> None:
    """Create the chunk table and the vec0 vector table of a new model index, inside the caller's transaction.

    Args:
        connection: An open connection with the sqlite-vec extension loaded.
        chunks_table: The name of the new chunk table.
        vectors_table: The name of the new vector table.
        dimensions: The dimensions of the model.
    """
    connection.execute(
        f"CREATE TABLE {chunks_table} ("
        "chunk_id INTEGER PRIMARY KEY, document_id TEXT NOT NULL, digest TEXT NOT NULL, chunk_text TEXT, "
        "processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, signature BLOB, UNIQUE (document_id, digest))"
    )
    connection.execute(_create_vectors_table_sql(vectors_table, dimensions))


def add_signature_column(connection: sqlite3.Connection, chunks_table: str) -> None:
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


def add_binary_column(connection: sqlite3.Connection, vectors_table: str, dimensions: int) -> None:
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
    if dimensions % 8 != 0 or has_binary_column(connection, vectors_table):
        return

    connection.execute("BEGIN IMMEDIATE")
    try:
        if has_binary_column(connection, vectors_table):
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


def has_binary_column(connection: sqlite3.Connection, vectors_table: str) -> bool:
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
