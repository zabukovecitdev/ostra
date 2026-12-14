from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from ostra.config.constants import (
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_DATABASE_PATH,
    DEFAULT_NEAR_DUPLICATE_THRESHOLD,
)
from ostra.embedding.embedding_model_registry import DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODELS
from ostra.splitting.chunking_strategy import ChunkingStrategy


class AppConfig(BaseSettings):
    """Hold the application settings.

    Each setting comes from the first of these that sets it: an environment variable with the OSTRA_ prefix, a
    keyword argument (the values of the config file), the default value. For example OSTRA_EMBEDDING_MODEL=bge-m3
    selects that model for one run. A list setting such as OSTRA_DIRECTORIES takes a JSON list. Paths accept a leading ~
    for the home directory.

    Attributes:
        database_path: Where the SQLite databases go. Each embedding model has its own file next to it, named after
            the path and the model, such as ostra-potion-multilingual-128m.db for ostra.db.
        directories: The folders to index.
        recursive: Index the files in the subfolders of the folders too. The --recursive option overrides it for one
            run.
        chunk_size_tokens: Tokens per chunk. None means the default chunk size of the embedding model.
        chunk_overlap_tokens: Tokens that consecutive chunks share.
        chunking_strategy: How a file that is not Markdown is split into chunks. Markdown files always use the
            Markdown splitter.
        embedding_model: The embedding model. The model decides the provider: the default runs in the ostra process,
            the Ollama models need a server.
        ollama_base_url: The address of the Ollama server. None means the OLLAMA_BASE_URL environment variable or the
            local default applies.
        near_duplicate_detection: Skip a new chunk that is almost the same as a stored chunk of another document.
        near_duplicate_threshold: The lowest estimated Jaccard similarity of the 3-word shingles that counts as a
            near-duplicate.
        binary_search: Search by the binary quantized vectors first, then rerank the candidates by the full vectors.
            False compares the query with every full vector. The --no-binary-search option turns it off for one run.
    """

    model_config = SettingsConfigDict(env_prefix="OSTRA_", frozen=True, extra="ignore")

    database_path: Path = DEFAULT_DATABASE_PATH
    directories: list[Path] = Field(default_factory=list)
    recursive: bool = False
    chunk_size_tokens: int | None = None
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.WORDS
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    ollama_base_url: str | None = None
    near_duplicate_detection: bool = True
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD
    binary_search: bool = True

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Let an environment variable override the values that the config file passes as keyword arguments."""
        return env_settings, init_settings

    @field_validator("database_path")
    @classmethod
    def _expand_database_path(cls, database_path: Path) -> Path:
        """Expand a leading ~ in the database path to the home directory."""
        return database_path.expanduser()

    @field_validator("directories")
    @classmethod
    def _expand_directories(cls, directories: list[Path]) -> list[Path]:
        """Expand a leading ~ in each folder to the home directory."""
        return [directory.expanduser() for directory in directories]

    @field_validator("chunk_size_tokens", "chunk_overlap_tokens", "near_duplicate_threshold", mode="before")
    @classmethod
    def _reject_bool(cls, value: object) -> object:
        """Reject true and false, which would otherwise count as the numbers 1 and 0."""
        if isinstance(value, bool):
            raise ValueError("must be an integer, not a boolean")

        return value

    @field_validator("near_duplicate_threshold")
    @classmethod
    def _check_near_duplicate_threshold(cls, threshold: float) -> float:
        """Accept only a similarity above 0 and at most 1."""
        if not 0 < threshold <= 1:
            raise ValueError("must be above 0 and at most 1")

        return threshold

    @field_validator("embedding_model")
    @classmethod
    def _check_embedding_model(cls, embedding_model: str) -> str:
        """Accept only a model that the model registry knows."""
        if embedding_model not in EMBEDDING_MODELS:
            raise ValueError(f"must be one of {', '.join(EMBEDDING_MODELS)}")

        return embedding_model


class FileConfig(AppConfig):
    """Hold the settings exactly as the config file stores them, without the OSTRA_ environment variables.

    Build it from keyword arguments, or from the text of a config file with model_validate_json. A missing setting
    takes its default value. The setup and the default config file use it, so that a temporary environment variable
    is not written into the config file.
    """

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Use the keyword arguments and the defaults only."""
        return (init_settings,)
