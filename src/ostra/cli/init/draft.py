from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from ostra.cli.init.prompter import Prompter
from ostra.models.app_config import AppConfig, FileConfig
from ostra.services.setup.ollama_check import OllamaStatus, check_ollama

MODEL_CHANGE = "model"
"""The settings that decide what the index holds, with the name the user sees. A change to one of them needs a run of
ostra index. The Ollama address is not one of them: another server with the same model makes the same vectors.
"""
INDEX_SETTING_NAMES = {
    "embedding_model": MODEL_CHANGE,
    "directories": "folders",
    "recursive": "subfolders",
    "chunk_size_tokens": "chunk size",
    "chunk_overlap_tokens": "chunk overlap",
    "database_path": "database",
}


@dataclass
class SetupDraft:
    """The answers of the setup so far. Each step reads and changes it.

    The setup does not ask about the near-duplicate settings or the binary search. The draft keeps them, so that
    saving the answers does not reset them.
    """

    embedding_model: str
    ollama_base_url: str | None
    directories: list[Path]
    recursive: bool
    database_path: Path
    chunk_size_tokens: int | None
    chunk_overlap_tokens: int
    near_duplicate_detection: bool
    near_duplicate_threshold: float
    binary_search: bool

    @classmethod
    def from_config(cls, config: AppConfig) -> SetupDraft:
        """Start the draft from the settings, so that each question offers the current value.

        The folders become absolute, so that a relative folder of the file and the same folder typed as an
        absolute path count as one folder.

        Args:
            config: The current settings, or the defaults.

        Returns:
            The draft.
        """
        return cls(
            embedding_model=config.embedding_model,
            ollama_base_url=config.ollama_base_url,
            directories=[folder.absolute() for folder in config.directories],
            recursive=config.recursive,
            database_path=config.database_path,
            chunk_size_tokens=config.chunk_size_tokens,
            chunk_overlap_tokens=config.chunk_overlap_tokens,
            near_duplicate_detection=config.near_duplicate_detection,
            near_duplicate_threshold=config.near_duplicate_threshold,
            binary_search=config.binary_search,
        )

    def copy(self) -> SetupDraft:
        """Return a copy that later answers do not change."""
        return replace(self, directories=list(self.directories))

    def to_config(self) -> AppConfig:
        """Validate the answers as settings, without the OSTRA_ environment variables.

        Returns:
            The settings to save.
        """
        return FileConfig(
            embedding_model=self.embedding_model,
            ollama_base_url=self.ollama_base_url,
            directories=self.directories,
            recursive=self.recursive,
            database_path=self.database_path,
            chunk_size_tokens=self.chunk_size_tokens,
            chunk_overlap_tokens=self.chunk_overlap_tokens,
            near_duplicate_detection=self.near_duplicate_detection,
            near_duplicate_threshold=self.near_duplicate_threshold,
            binary_search=self.binary_search,
        )


@dataclass(frozen=True)
class SetupServices:
    """The outside systems that the setup talks to. Tests replace them."""

    check_ollama: Callable[[str, str], OllamaStatus] = check_ollama


@dataclass
class SetupContext:
    """What each setup step needs: the prompter, the answers so far and the outside systems.

    Attributes:
        prompter: Asks the questions.
        draft: The answers so far.
        config_path: The config file that the setup writes.
        services: The outside systems.
        given_directories: Folders from the --directory option. They are added after the user decides about the
            configured folders.
        starting: The settings when the setup started, to tell which answers change the index.
    """

    prompter: Prompter
    draft: SetupDraft
    config_path: Path
    services: SetupServices = field(default_factory=SetupServices)
    given_directories: list[Path] = field(default_factory=list)
    starting: SetupDraft | None = None

    def index_changes(self) -> tuple[str, ...]:
        """Name the answers so far that need a run of ostra index."""
        return index_changes(self.starting or self.draft, self.draft)


def index_changes(before: SetupDraft, after: SetupDraft) -> tuple[str, ...]:
    """Name the settings that changed and need a run of ostra index to apply.

    Args:
        before: The settings when the setup started.
        after: The answers.

    Returns:
        The names of the changed settings, in a fixed order. The order of the folders does not count.
    """
    return tuple(
        name for key, name in INDEX_SETTING_NAMES.items() if _comparable(before, key) != _comparable(after, key)
    )


def _comparable(draft: SetupDraft, key: str) -> object:
    """Return a setting in a form that compares equal when only the order of the folders differs."""
    value = getattr(draft, key)
    return frozenset(value) if isinstance(value, list) else value
