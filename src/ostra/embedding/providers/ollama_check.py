import threading
from concurrent.futures import Future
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
UNREACHABLE_ERRORS = (ConnectionError, TimeoutError, httpx.HTTPError, ResponseError, ValueError)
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
    """Ask the server for its model list in a thread, and wait for the answer until the timeout.

    The timeout of the client covers neither the lookup of the host name nor the whole of a slow answer, and Python
    handles no Ctrl-C during the lookup. Waiting for a thread has a real time limit and can be interrupted. The
    thread is a daemon, so that a lookup that still runs does not keep the program from ending.

    Raises:
        TimeoutError: When the server did not answer in time. The client errors pass through.
    """
    answer: Future[set[str]] = Future()
    threading.Thread(target=_answer_with_model_names, args=(answer, base_url, timeout), daemon=True).start()
    try:
        return answer.result(timeout)
    except TimeoutError:
        raise TimeoutError(f"No answer within {timeout:g} seconds.") from None


def _answer_with_model_names(answer: Future[set[str]], base_url: str, timeout: float) -> None:
    """Put the model names of the server, or the error of the client, in the answer."""
    try:
        response = Client(host=base_url, timeout=timeout).list()
        answer.set_result({_with_tag(model.model) for model in response.models if model.model})
    except Exception as error:
        answer.set_exception(error)


def _with_tag(name: str) -> str:
    """Add the default tag to a model name without a tag, so that bge-m3 and bge-m3:latest compare equal."""
    return name if ":" in name else f"{name}{DEFAULT_TAG}"
