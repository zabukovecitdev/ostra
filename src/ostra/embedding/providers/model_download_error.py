from pathlib import Path


class ModelDownloadError(ConnectionError):
    """Report that the files of a FastEmbed model could not be downloaded or loaded.

    It is a ConnectionError, so that code that handles a lost connection handles it too.
    """

    def __init__(self, model_id: str, cache_directory: Path, reason: str) -> None:
        super().__init__(
            f"The embedding model {model_id} could not be loaded: {reason} "
            f"ostra downloads the model from Hugging Face (huggingface.co) on first use into {cache_directory}, "
            "so the first run needs internet access. Check the connection and run the command again, "
            "or choose an Ollama model with ostra config model."
        )
        self.model_id = model_id
        self.cache_directory = cache_directory
