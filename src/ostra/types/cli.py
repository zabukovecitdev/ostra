from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ostra.config.app_config import AppConfig, FileConfig
from ostra.embedding.providers.ollama_check import check_ollama

if TYPE_CHECKING:
    from ostra.cli.init.prompter import Prompter
    from ostra.types.embedding import OllamaStatus

MODEL_CHANGE = "model"
"""The name of the embedding model setting in the list of index changes. A new model needs a new index."""
INDEX_SETTING_NAMES = {
    "embedding_model": MODEL_CHANGE,
    "directories": "folders",
    "recursive": "subfolders",
    "chunk_size_tokens": "chunk size",
    "chunk_overlap_tokens": "chunk overlap",
    "database_path": "database",
}
"""The settings that decide what the index holds, with the name the user sees. A change to one of them needs a run of
ostra index. The Ollama address is not one of them: another server with the same model makes the same vectors.
"""


@dataclass(frozen=True)
class SearchOutputOptions:
    """Hold how the search results are printed.

    Attributes:
        full_text: Print the whole text of each chunk instead of its first characters.
        as_json: Print the results as JSON instead of text.
    """

    full_text: bool = False
    as_json: bool = False


@dataclass
class SetupDraft:
    """The answers of the setup so far. Each step reads and changes it.

    The setup does not ask about the near-duplicate settings or the binary search. The draft keeps them, so that
    saving the answers does not reset them.

    Attributes:
        embedding_model: The chosen embedding model.
        ollama_base_url: The address of the Ollama server, or None for the default.
        directories: The folders to index.
        recursive: Index the files in the subfolders of the folders too.
        database_path: The SQLite database file.
        chunk_size_tokens: Tokens per chunk. None means the default chunk size of the embedding model.
        chunk_overlap_tokens: Tokens that consecutive chunks share.
        near_duplicate_detection: Kept from the loaded settings: skip near-duplicate chunks of another document.
        near_duplicate_threshold: Kept from the loaded settings: the lowest similarity that counts as a near-duplicate.
        binary_search: Kept from the loaded settings: search by the binary vectors first, then rerank.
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
    """The outside systems that the setup talks to. Tests replace them.

    Attributes:
        check_ollama: Ask an Ollama server at an address whether it has a model.
    """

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


@dataclass(frozen=True)
class SetupResult:
    """The saved settings and what the user must do so that the index follows them.

    Attributes:
        config: The saved settings.
        index_changes: The names of the changed settings that need a run of ostra index, such as model or chunk size.
    """

    config: AppConfig
    index_changes: tuple[str, ...]

    @property
    def model_changed(self) -> bool:
        """Tell whether the model changed, so that searches find nothing until the new index is filled."""
        return MODEL_CHANGE in self.index_changes


@dataclass(frozen=True)
class Choice:
    """One option of a select question.

    Attributes:
        title: The text of the option that the user sees.
        value: The answer that the question returns when the user picks the option.
        description: An optional explanation shown below the options while the option is selected. Empty shows none.
    """

    title: str
    value: str
    description: str = ""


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
