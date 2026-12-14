import httpx
from ollama import Client, ResponseError

from ostra.config.ollama_settings import OllamaSettings
from ostra.embedding.embedding_model_spec import EmbeddingModelSpec
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.embedding.providers.ollama_model_missing_error import OllamaModelMissingError
from ostra.embedding.providers.ollama_unavailable_error import OllamaUnavailableError

DEFAULT_TAG = ":latest"
"""The tag that Ollama assumes when a model name has none."""
MODEL_NOT_FOUND_STATUS = 404
"""The HTTP status of an Ollama answer for a model that the server does not have."""


def pull_command(provider_model: str) -> str:
    """Return the command that downloads the model to the Ollama server.

    Args:
        provider_model: The Ollama name of the model.

    Returns:
        The ollama pull command, without the default tag.
    """
    return f"ollama pull {provider_model.removesuffix(DEFAULT_TAG)}"


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Create embeddings with a model that runs on an Ollama server."""

    def __init__(self, spec: EmbeddingModelSpec, settings: OllamaSettings) -> None:
        super().__init__(spec)
        self._base_url = settings.base_url
        self._client = Client(host=settings.base_url)

    def _embed(self, text: str) -> list[float]:
        """Send the text to the Ollama server and return its embedding vector.

        The server must not cut the text. A text that is too long makes the request fail, so that no chunk is
        stored with a vector of a shortened text.

        Args:
            text: The text to embed, with its prefix.

        Returns:
            The embedding vector that the model returns for the text.

        Raises:
            OllamaUnavailableError: When the server cannot be reached or does not answer in time.
            OllamaModelMissingError: When the server does not have the model.
            ResponseError: When the server answers with another error.
            ValueError: When the server response contains no embedding.
        """
        try:
            response = self._client.embed(model=self._spec.provider_model, input=text, truncate=False)
        except (ConnectionError, httpx.TransportError) as error:
            raise OllamaUnavailableError(self._base_url, self._spec.model_id) from error
        except ResponseError as error:
            if error.status_code != MODEL_NOT_FOUND_STATUS:
                raise
            command = pull_command(self._spec.provider_model)
            raise OllamaModelMissingError(self._base_url, self._spec.model_id, command) from error

        if not response.embeddings:
            raise ValueError(f"Ollama response contains no embedding. Model={self._spec.provider_model}")

        return list(response.embeddings[0])
