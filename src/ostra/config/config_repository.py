import json
import logging
import os
from pathlib import Path
from typing import Literal

from platformdirs import user_config_path
from pydantic import ValidationError

from ostra.config.app_config import AppConfig, FileConfig
from ostra.config.constants import APP_NAME
from ostra.utils.owner_only import ensure_owner_only_directory, open_owner_only_file

LEGACY_CONFIG_PATH = Path.home() / "ostra" / "config.json"
"""Earlier versions kept the config file here. An existing file at this path stays in use."""
DEFAULT_CONFIG_PATH = user_config_path(APP_NAME) / "config.json"
"""Location of the config file in the user config folder of the application."""

logger = logging.getLogger(__name__)


def default_config_path() -> Path:
    """Return the location of the config file that the application reads by default.

    Returns:
        The legacy config file at ~/ostra/config.json when it exists. Otherwise the config file in the
        user config folder of the current operating system.
    """
    if LEGACY_CONFIG_PATH.exists():
        return LEGACY_CONFIG_PATH

    return DEFAULT_CONFIG_PATH


def load_config(config_path: Path | None = None) -> AppConfig:
    """Read the application settings from the JSON config file and the OSTRA_ environment variables.

    Create the config file with the default settings when it does not exist. Each missing key uses its default
    value. An environment variable overrides the key of the same name in the file.

    Args:
        config_path: Location of the JSON config file. Defaults to the path from default_config_path.

    Returns:
        The application settings.

    Raises:
        ValueError: When the config file does not contain a valid JSON object or when a setting is not valid.
    """
    if config_path is None:
        config_path = default_config_path()

    if not config_path.exists():
        logger.info("Config file not found. Creating it. Path=%s", config_path)
        _write_default_config(config_path)

    text = _read_config_text(config_path)
    try:
        return AppConfig(**json.loads(text))
    except ValidationError as error:
        raise ValueError(f"Config file has invalid settings. Path={config_path}\n{error}") from error


def save_config(config: AppConfig, config_path: Path | None = None) -> None:
    """Write the application settings to the JSON config file with owner-only permissions.

    Replace the existing file. Create the parent directory when it is missing. Leave out the unset optional keys, so
    that a model change takes the chunk size of the new model.

    Args:
        config: The settings to write.
        config_path: Location of the JSON config file. Defaults to the path from default_config_path.
    """
    if config_path is None:
        config_path = default_config_path()

    _write_config_file(config_path, config.model_dump_json(indent=2, exclude_none=True))


def with_environment(config: AppConfig) -> AppConfig:
    """Apply the OSTRA_ environment variables over the settings, as load_config does for the file values.

    Args:
        config: The settings, for example the values of the config file without the environment.

    Returns:
        The settings where each OSTRA_ variable that is set replaces the value of the same setting.

    Raises:
        ValidationError: When an OSTRA_ variable is not a valid setting.
    """
    return AppConfig(**config.model_dump())


def read_config_file(config_path: Path) -> AppConfig | None:
    """Read the settings of the config file alone, without the OSTRA_ environment variables.

    Unlike load_config, it does not create a missing file.

    Args:
        config_path: Location of the JSON config file.

    Returns:
        The settings of the file, or None when the file does not exist.

    Raises:
        ValueError: When the config file does not contain a valid JSON object or when a setting is not valid.
    """
    if not config_path.exists():
        return None

    text = _read_config_text(config_path)
    try:
        return FileConfig.model_validate_json(text)
    except ValidationError as error:
        raise ValueError(f"Config file has invalid settings. Path={config_path}\n{error}") from error


def add_directory(directory: Path, config_path: Path) -> bool:
    """Add a folder to the directories list of the config file and keep the other settings of the file.

    Read the file without the OSTRA_ environment variables, so that a temporary variable is not written into it.

    Args:
        directory: The folder to add. Nothing changes when the list already has it.
        config_path: Location of the JSON config file.

    Returns:
        True when the folder was added, False when the list already had it.

    Raises:
        ValueError: When the config file does not contain a valid JSON object or when a setting is not valid.
    """
    return _add_path("directories", directory, config_path)


def add_file(file: Path, config_path: Path) -> bool:
    """Add a single file to the files list of the config file, in the same way as add_directory adds a folder.

    Args:
        file: The file to add. Nothing changes when the list already has it.
        config_path: Location of the JSON config file.

    Returns:
        True when the file was added, False when the list already had it.

    Raises:
        ValueError: When the config file does not contain a valid JSON object or when a setting is not valid.
    """
    return _add_path("files", file, config_path)


def _read_config_text(config_path: Path) -> str:
    """Read the text of the config file and check that it holds a JSON object.

    Args:
        config_path: Location of the JSON config file.

    Returns:
        The text of the file.

    Raises:
        ValueError: When the file does not contain a valid JSON object.
    """
    text = config_path.read_text()
    try:
        file_values = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Config file is not valid JSON. Path={config_path}") from error

    if not isinstance(file_values, dict):
        raise ValueError(f"Config file must contain a JSON object. Path={config_path}")

    return text


def _add_path(key: Literal["directories", "files"], path: Path, config_path: Path) -> bool:
    """Add a path to a list of the config file, and return False when the list already has it."""
    config = read_config_file(config_path) or AppConfig.model_construct()
    paths = getattr(config, key)
    if path in paths:
        return False

    save_config(config.model_copy(update={key: [*paths, path]}), config_path)
    return True


def _write_default_config(config_path: Path) -> None:
    """Write the default settings to a new config file with owner-only permissions.

    The defaults come from FileConfig, which skips the environment variables, so that they are not written into the
    file.

    Args:
        config_path: Location of the JSON config file to create.
    """
    save_config(FileConfig(), config_path)


def _write_config_file(config_path: Path, text: str) -> None:
    """Write the JSON text to the config file with owner-only permissions.

    Create the parent directory when it is missing. Set owner-only permissions on the directory and the file.

    Args:
        config_path: Location of the JSON config file.
        text: The JSON text to write.
    """
    ensure_owner_only_directory(config_path.parent)
    file_descriptor = open_owner_only_file(config_path, truncate=True)
    with os.fdopen(file_descriptor, "w") as config_file:
        config_file.write(f"{text}\n")
