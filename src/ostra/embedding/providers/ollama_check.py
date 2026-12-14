from dataclasses import dataclass

import httpx
from ollama import Client, ResponseError

from ostra.config.app_config import AppConfig
from ostra.embedding.embedding_model_factory import ollama_base_url
from ostra.embedding.embedding_model_registry import get_model_spec
from ostra.embedding.embedding_provider_name import EmbeddingProviderName
from ostra.embedding.providers.ollama_embedding_provider import DEFAULT_TAG, pull_command
from ostra.embedding.providers.ollama_model_missing_error import OllamaModelMissingError
from ostra.embedding.providers.ollama_unavailable_error import OllamaUnavailableError

CONNECT_TIMEOUT_SECONDS = 5.0
"""Seconds that the setup waits for the Ollama server to answer."""
LIST_TIMEOUT_SECONDS = 1.0
"""Seconds that the model list of the setup waits, so that a user without an Ollama server does not wait to see it."""
UNREACHABLE_ERRORS = (ConnectionError, httpx.HTTPError, ResponseError, ValueError)
"""The errors of a server that does not answer, or whose answer is not an Ollama model list (a server that is not
Ollama)."""


@dataclass(frozen=True)
class OllamaStatus:
    """What an Ollama server reported about itself and one model.

    Attributes:
        reachable: Whether the server answered.
        model_present: Whether the server has the model.
        error: Why the server could not be reached. Empty when it answered.
    """

    reachable: bool
    model_present: bool = False
    error: str = ""


def check_ollama(base_url: str, provider_model: str) -> OllamaStatus:
    """Ask an Ollama server whether it runs and whether it has the model.

    Args:
        base_url: The address of the server, for example http://localhost:11434.
        provider_model: The Ollama name of the model, for example bge-m3:latest.

    Returns:
        Whether the server answered, whether it has the model, and the error when it did not answer. A server that is
        not Ollama, whose answer is not an Ollama model list, counts as not answering.
    """
    try:
        names = _fetch_model_names(base_url, CONNECT_TIMEOUT_SECONDS)
    except UNREACHABLE_ERRORS as error:
        return OllamaStatus(reachable=False, error=str(error))

    return OllamaStatus(reachable=True, model_present=_with_tag(provider_model) in names)


def require_ollama_model(config: AppConfig) -> None:
    """Check that the Ollama server of the configured model answers and has the model. Skip models without Ollama.

    Args:
        config: The settings, with the embedding model and the Ollama address.

    Raises:
        OllamaUnavailableError: When the server does not answer.
        OllamaModelMissingError: When the server does not have the model.
    """
    spec = get_model_spec(config.embedding_model)
    if spec.provider is not EmbeddingProviderName.OLLAMA:
        return

    address = ollama_base_url(config)
    status = check_ollama(address, spec.provider_model)
    if not status.reachable:
        raise OllamaUnavailableError(address, spec.model_id)

    if not status.model_present:
        raise OllamaModelMissingError(address, spec.model_id, pull_command(spec.provider_model))


def list_ollama_models(base_url: str, timeout: float = LIST_TIMEOUT_SECONDS) -> set[str] | None:
    """List the models that an Ollama server has, with their tags.

    Args:
        base_url: The address of the server, for example http://localhost:11434.
        timeout: The seconds to wait for the server before it counts as unreachable.

    Returns:
        The names with tags, such as bge-m3:latest. None when the server does not answer.
    """
    try:
        return _fetch_model_names(base_url, timeout)
    except UNREACHABLE_ERRORS:
        return None


def _fetch_model_names(base_url: str, timeout: float) -> set[str]:
    """Ask the server for its model list and return the names with tags. The client errors pass through."""
    response = Client(host=base_url, timeout=timeout).list()
    return {_with_tag(model.model) for model in response.models if model.model}


def _with_tag(name: str) -> str:
    """Add the default tag to a model name without a tag, so that bge-m3 and bge-m3:latest compare equal."""
    return name if ":" in name else f"{name}{DEFAULT_TAG}"
