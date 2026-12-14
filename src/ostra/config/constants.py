from platformdirs import user_cache_path, user_data_path

APP_NAME = "ostra"
"""Name of the application, used for its data, cache and config folders."""
DATA_DIRECTORY = user_data_path(APP_NAME)
"""Folder of the application data, such as the default database."""
MODEL_CACHE_DIRECTORY = user_cache_path(APP_NAME) / "models"
"""The models that run in the ostra process are downloaded here on first use."""
DEFAULT_DATABASE_PATH = DATA_DIRECTORY / "ostra.db"
"""Location of the database when the config file does not set one."""
DEFAULT_CHUNK_OVERLAP_TOKENS = 50
"""Tokens that two neighbouring chunks share when the config file does not set the overlap."""
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.85
"""Estimated Jaccard similarity from which a chunk counts as a near duplicate of a chunk of another document."""
BINARY_SEARCH_CANDIDATES = 20
"""The chunks that the binary search takes by Hamming distance before it reranks them by the full vector."""
OWNER_ONLY_DIRECTORY_MODE = 0o700
"""Permission mode of a folder that only its owner may open."""
OWNER_ONLY_FILE_MODE = 0o600
"""Permission mode of a file that only its owner may read and write."""

NO_DIRECTORIES_MESSAGE = (
    "No folders are configured. Run ostra index in a folder to index it and add it to the list, or run ostra config."
)
"""The message of ostra index --all when the config file lists no folders."""

STOPPED_EARLY_MESSAGE = "Stopped before the end. The finished files are saved. Run ostra index again to do the rest."
"""The message of ostra index when Ctrl-C or SIGTERM stopped it after a file."""
