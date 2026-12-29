import threading
import time

import httpx
import pytest
from ollama import ListResponse

from ostra.config.app_config import AppConfig
from ostra.embedding.providers import ollama_check
from ostra.embedding.providers.ollama_check import check_ollama, list_ollama_models, require_ollama_model
from ostra.embedding.providers.ollama_embedding_provider import pull_command
from ostra.embedding.providers.ollama_model_missing_error import OllamaModelMissingError
from ostra.embedding.providers.ollama_unavailable_error import OllamaUnavailableError


class FakeClient:
    """Stand in for the Ollama client and return a fixed model list, or raise an error.

    Attributes:
        models: The model names that list returns.
        error: The error that list raises, or None to return the models.
        release: Set to let list go on. A test clears it to make the server hang.
        hosts: The address of each client that was created.
        timeouts: The timeout of each client that was created.
    """

    models: list[str] = []
    error: Exception | None = None
    release: threading.Event = threading.Event()
    hosts: list[str] = []
    timeouts: list[float] = []

    def __init__(self, host: str, timeout: float) -> None:
        FakeClient.hosts.append(host)
        FakeClient.timeouts.append(timeout)

    def list(self) -> ListResponse:
        FakeClient.release.wait()
        if FakeClient.error is not None:
            raise FakeClient.error
        return ListResponse(models=[ListResponse.Model(model=name) for name in FakeClient.models])


@pytest.fixture(autouse=True)
def fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the Ollama client, so that no test calls a server."""
    FakeClient.models, FakeClient.error, FakeClient.hosts, FakeClient.timeouts = [], None, [], []
    FakeClient.release = threading.Event()
    FakeClient.release.set()
    monkeypatch.setattr(ollama_check, "Client", FakeClient)


def test_check_ollama__model_pulled__reports_present() -> None:
    """Report the model as present when the server lists it."""
    FakeClient.models = ["bge-m3:latest", "llama3:8b"]

    assert check_ollama("http://server:11434", "bge-m3:latest") == ollama_check.OllamaStatus(True, True)
    assert FakeClient.hosts == ["http://server:11434"]


def test_check_ollama__listed_without_tag__matches_latest() -> None:
    """Treat a name without a tag as the latest tag."""
    FakeClient.models = ["bge-m3"]

    assert check_ollama("http://server:11434", "bge-m3:latest").model_present


def test_check_ollama__other_tag_only__reports_missing() -> None:
    """Report the model as missing when the server has another tag only."""
    FakeClient.models = ["bge-m3:567m"]

    status = check_ollama("http://server:11434", "bge-m3:latest")

    assert (status.reachable, status.model_present) == (True, False)


@pytest.mark.parametrize(
    "error",
    [ConnectionError("refused"), httpx.ConnectTimeout("timed out"), ValueError("not an Ollama answer")],
)
def test_check_ollama__server_down__reports_unreachable(error: Exception) -> None:
    """Report the server as unreachable with the error text."""
    FakeClient.error = error

    status = check_ollama("http://server:11434", "bge-m3:latest")

    assert (status.reachable, status.model_present) == (False, False)
    assert status.error


def test_check_ollama__client_ignores_its_timeout__reports_unreachable_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop waiting at the time limit, also when the client hangs in a host name lookup that its timeout misses."""
    monkeypatch.setattr(ollama_check, "CONNECT_TIMEOUT_SECONDS", 0.05)
    FakeClient.release.clear()
    started = time.monotonic()

    status = check_ollama("http://server:11434", "bge-m3:latest")

    FakeClient.release.set()
    assert time.monotonic() - started < 2
    assert status == ollama_check.OllamaStatus(reachable=False, error="No answer within 0.05 seconds.")


def test_list_ollama_models__names_with_and_without_tag__returns_names_with_tags() -> None:
    """Return the model names with tags, and add the latest tag to a name without one."""
    FakeClient.models = ["bge-m3:latest", "mxbai-embed-large"]

    assert list_ollama_models("http://server:11434") == {"bge-m3:latest", "mxbai-embed-large:latest"}
    assert FakeClient.hosts == ["http://server:11434"]


@pytest.mark.parametrize(
    "error",
    [ConnectionError("refused"), httpx.ConnectTimeout("timed out"), ValueError("not an Ollama answer")],
)
def test_list_ollama_models__server_down__returns_none(error: Exception) -> None:
    """Return None when the server does not answer, so that the caller can say it is not reachable."""
    FakeClient.error = error

    assert list_ollama_models("http://server:11434") is None


def test_list_ollama_models__default_timeout__waits_one_second() -> None:
    """Wait one second at most for the listing, so that a user without a server is not kept waiting."""
    list_ollama_models("http://server:11434")

    assert FakeClient.timeouts == [1.0]


def test_pull_command__latest_tag__leaves_tag_out() -> None:
    """Print the short model name for the latest tag."""
    assert pull_command("mxbai-embed-large:latest") == "ollama pull mxbai-embed-large"


def test_require_ollama_model__model_pulled__passes() -> None:
    """Pass when the server of the configured Ollama model has it."""
    FakeClient.models = ["bge-m3:latest"]

    require_ollama_model(AppConfig(embedding_model="bge-m3", ollama_base_url="http://server:11434"))

    assert FakeClient.hosts == ["http://server:11434"]


def test_require_ollama_model__server_down__raises_unavailable() -> None:
    """Raise the error that tells how to point ostra to a running server."""
    FakeClient.error = ConnectionError("refused")

    with pytest.raises(OllamaUnavailableError):
        require_ollama_model(AppConfig(embedding_model="bge-m3"))


def test_require_ollama_model__model_missing__raises_with_pull_command() -> None:
    """Raise the error that names the command which downloads the model."""
    with pytest.raises(OllamaModelMissingError, match="ollama pull bge-m3"):
        require_ollama_model(AppConfig(embedding_model="bge-m3"))


def test_require_ollama_model__local_model__asks_no_server() -> None:
    """Skip the check for a model that runs in the ostra process."""
    require_ollama_model(AppConfig(embedding_model="potion-multilingual-128m"))

    assert FakeClient.hosts == []
