import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ostra.embedding.embedding_model_spec import EmbeddingModelSpec
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.embedding.providers.model_download_error import ModelDownloadError

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)


def load_text_embedding(model_name: str, cache_dir: str) -> TextEmbedding:
    """Load a FastEmbed model, and import FastEmbed only now.

    FastEmbed and onnxruntime take seconds to import on the first run after an install, so commands that embed
    nothing, such as ostra status, do not import them.

    Args:
        model_name: The FastEmbed name of the model.
        cache_dir: The folder of the downloaded model files.

    Returns:
        The loaded model.
    """
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


class FastEmbedEmbeddingProvider(EmbeddingProvider):
    """Create embeddings in the ostra process with FastEmbed, on the CPU.

    The model files come from Hugging Face on first use and stay in the cache folder, so that later runs work
    offline. The model loads on the first text, so that commands that embed nothing do not download it.
    """

    def __init__(self, spec: EmbeddingModelSpec, cache_directory: Path) -> None:
        super().__init__(spec)
        self._cache_directory = cache_directory
        self._model: TextEmbedding | None = None

    def _embed(self, text: str) -> list[float]:
        """Run the model on the text and return its embedding vector.

        Args:
            text: The text to embed, with its prefix.

        Returns:
            The embedding vector that the model creates for the text.

        Raises:
            ValueError: When the model returns no embedding.
        """
        embedding = next(iter(self._loaded_model().embed([text])), None)
        if embedding is None:
            raise ValueError(f"FastEmbed returned no embedding. Model={self._spec.provider_model}")

        return [float(value) for value in embedding]

    def _loaded_model(self) -> TextEmbedding:
        """Return the model, and load it on the first call. The first load downloads the model files.

        Returns:
            The FastEmbed model.

        Raises:
            ModelDownloadError: When the model files cannot be downloaded or loaded, for example without internet
                access on the first run.
        """
        if self._model is None:
            logger.info(
                "Loading the embedding model. It is downloaded on first use. Model=%s Cache=%s",
                self._spec.provider_model,
                self._cache_directory,
            )
            try:
                self._model = load_text_embedding(
                    model_name=self._spec.provider_model, cache_dir=str(self._cache_directory)
                )
            except (ValueError, OSError) as error:
                raise ModelDownloadError(self._spec.model_id, self._cache_directory, str(error)) from error

        return self._model
