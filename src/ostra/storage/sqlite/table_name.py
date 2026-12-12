import re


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
