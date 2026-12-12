from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ostra.types.embedding import OllamaStatus
    from ostra.types.storage import ModelIndexStatistics


@dataclass(frozen=True)
class IndexStatus:
    """Describe the database and the index of each embedding model in it.

    Attributes:
        database_path: The SQLite database file.
        database_bytes: The size of the database and its log files, or None when the database does not exist yet.
        indexes: The statistics of each model index.
        error: Why the database could not be read, or None.
    """

    database_path: Path
    database_bytes: int | None
    indexes: list[ModelIndexStatistics]
    error: str | None = None


@dataclass(frozen=True)
class OllamaConnection:
    """Describe the Ollama server and its answer.

    Attributes:
        base_url: The address of the server, from the config file, OLLAMA_BASE_URL or the local default.
        model: The Ollama name of the model that the server must have, or None when the model does not run on
            Ollama.
        status: Whether the server answered and whether it has the model, or None when the model does not run on
            Ollama and the server was not asked.
    """

    base_url: str
    model: str | None
    status: OllamaStatus | None


@dataclass(frozen=True)
class AppStatus:
    """Give an overview of the settings, the index and the Ollama connection.

    Attributes:
        config_path: The config file.
        config_exists: Whether the config file exists. Without it, the default settings apply.
        embedding_model: The model that index and search use.
        folders: The configured folders.
        recursive: Whether the subfolders are indexed too.
        index: The database and the index of each model.
        ollama: The Ollama server and whether it answers.
        coverage: How the files in the folders compare with the index of the current model, or None when that
            index cannot be read or does not exist.
    """

    config_path: Path
    config_exists: bool
    embedding_model: str
    folders: list[FolderStatus]
    recursive: bool
    index: IndexStatus
    ollama: OllamaConnection
    coverage: FolderCoverage | None


@dataclass(frozen=True)
class FolderCoverage:
    """Compare the files in the configured folders with the files in the index of the current model.

    The files are compared by path, without reading them, so a file that changed since it was indexed is not
    noticed.

    Attributes:
        files_in_folders: The supported files in the folders.
        indexed: How many of them have chunks in the index.
        not_indexed: How many of them have no chunks: new files, or files that ostra skips, such as scanned PDFs.
        gone: The indexed files that are no longer in the folders and that the next ostra index removes. A file under
            a folder that is not found, such as a drive that is not connected, is kept and not counted.
    """

    files_in_folders: int
    indexed: int
    not_indexed: int
    gone: int


@dataclass(frozen=True)
class FolderStatus:
    """Hold a configured folder and whether it exists.

    Attributes:
        path: The configured folder.
        exists: Whether the folder exists. A missing folder can be on a drive that is not connected.
    """

    path: Path
    exists: bool
