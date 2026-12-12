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
