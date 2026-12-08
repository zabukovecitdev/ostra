from platformdirs import user_cache_path, user_data_path

APP_NAME = "ostra"
DATA_DIRECTORY = user_data_path(APP_NAME)
MODEL_CACHE_DIRECTORY = user_cache_path(APP_NAME) / "models"
"""The models that run in the ostra process are downloaded here on first use."""
DEFAULT_DATABASE_PATH = DATA_DIRECTORY / "ostra.db"
DEFAULT_CHUNK_OVERLAP_TOKENS = 50
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.85
OWNER_ONLY_DIRECTORY_MODE = 0o700
OWNER_ONLY_FILE_MODE = 0o600

NO_DIRECTORIES_MESSAGE = (
    "No folders are configured. Run ostra index in a folder to index it and add it to the list, or run ostra init."
)
"""The message of ostra index --all when the config file lists no folders."""

STOPPED_EARLY_MESSAGE = "Stopped before the end. The finished files are saved. Run ostra index again to do the rest."
"""The message of ostra index when Ctrl-C or SIGTERM stopped it after a file."""
