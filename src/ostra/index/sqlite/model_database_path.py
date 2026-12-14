from pathlib import Path


def model_database_path(database_path: Path, model_id: str) -> Path:
    """Return the database file of an embedding model, next to the configured database path.

    Each model has its own file, named after the configured file and the model, so that the default ostra.db
    becomes ostra-potion-multilingual-128m.db for the default model.

    Args:
        database_path: The configured database path.
        model_id: The ID of the embedding model.

    Returns:
        The database file of the model.
    """
    return database_path.with_name(f"{database_path.stem}-{model_id}{database_path.suffix}")


def model_database_paths(database_path: Path) -> list[Path]:
    """Return the database files of every model that exist next to the configured database path.

    Args:
        database_path: The configured database path.

    Returns:
        The files, sorted by name.
    """
    return sorted(database_path.parent.glob(f"{database_path.stem}-*{database_path.suffix}"))
