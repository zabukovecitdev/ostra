import httpx
from ollama import Client

from ostra.errors.ollama_unavailable_error import OllamaUnavailableError
from ostra.models.embedding_model_spec import EmbeddingModelSpec
from ostra.models.ollama_settings import OllamaSettings
from ostra.providers.embeddings.embedding_provider import EmbeddingProvider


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
            ValueError: When the server response contains no embedding.
        """
        try:
            response = self._client.embed(model=self._spec.provider_model, input=text, truncate=False)
        except (ConnectionError, httpx.TransportError) as error:
            raise OllamaUnavailableError(self._base_url, self._spec.model_id) from error

        if not response.embeddings:
            raise ValueError(f"Ollama response contains no embedding. Model={self._spec.provider_model}")

        return list(response.embeddings[0])
