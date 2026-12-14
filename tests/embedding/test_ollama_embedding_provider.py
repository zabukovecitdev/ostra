import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import make_spec
from ollama import ResponseError

from ostra.config.ollama_settings import OllamaSettings
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.embedding.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from ostra.embedding.providers.ollama_model_missing_error import OllamaModelMissingError
from ostra.embedding.providers.ollama_unavailable_error import OllamaUnavailableError
from ostra.embedding.vector import Vector

SPEC = make_spec("test-model", 3, query_prefix="query: ", document_prefix="doc: ")
"""An Ollama model with 3 dimensions and query and document prefixes."""


@pytest.fixture
def fake_server() -> Iterator[HTTPServer]:
    """Run a local HTTP server that imitates the Ollama embed endpoint."""
    FakeOllamaHandler.status = 200
    server = HTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


class FakeOllamaHandler(BaseHTTPRequestHandler):
    """Answer embed requests with a fixed response and remember the last request body.

    Attributes:
        response_body: The JSON body of each response.
        last_request: The JSON body of the last request.
        status: The HTTP status of each response.
    """

    response_body: dict = {}
    last_request: dict = {}
    status: int = 200

    def do_POST(self) -> None:
        """Read the JSON request and reply with the configured response body."""
        length = int(self.headers["Content-Length"])
        type(self).last_request = json.loads(self.rfile.read(length))
        body = json.dumps(type(self).response_body).encode("utf-8")
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output free of request logs."""


def make_provider(server: HTTPServer) -> OllamaEmbeddingProvider:
    """Build a provider for the fake server."""
    host, port = server.server_address
    return OllamaEmbeddingProvider(SPEC, OllamaSettings(base_url=f"http://{host}:{port}"))


def test_ollama_embedding_provider__is_an_embedding_provider() -> None:
    """Implement the embedding provider interface."""
    assert issubclass(OllamaEmbeddingProvider, EmbeddingProvider)


def test_embed_document__server_returns_vector__returns_vector_with_model_id(fake_server: HTTPServer) -> None:
    """Return the embedding from the server response, stamped with the model ID."""
    FakeOllamaHandler.response_body = {"embeddings": [[0.1, 0.2, 0.3]]}

    vector = make_provider(fake_server).embed_document("hello")

    assert vector == Vector(model_id="test-model", values=(0.1, 0.2, 0.3))


def test_embed_document__text_sent__posts_model_prefixed_input_and_no_truncation(fake_server: HTTPServer) -> None:
    """Send the Ollama model name, the text with the document prefix, and the order not to cut the text."""
    FakeOllamaHandler.response_body = {"embeddings": [[0.1, 0.2, 0.3]]}

    make_provider(fake_server).embed_document("hello")

    assert FakeOllamaHandler.last_request == {"model": "test-model:latest", "input": "doc: hello", "truncate": False}


def test_embed_query__text_sent__posts_input_with_query_prefix(fake_server: HTTPServer) -> None:
    """Put the query prefix, and not the document prefix, in front of a query."""
    FakeOllamaHandler.response_body = {"embeddings": [[0.1, 0.2, 0.3]]}

    make_provider(fake_server).embed_query("hello")

    assert FakeOllamaHandler.last_request["input"] == "query: hello"


def test_embed_document__no_embedding_in_response__raises_value_error(fake_server: HTTPServer) -> None:
    """Raise ValueError when the server response contains no embedding."""
    FakeOllamaHandler.response_body = {"embeddings": []}

    with pytest.raises(ValueError, match="contains no embedding"):
        make_provider(fake_server).embed_document("hello")


def test_embed_document__vector_has_wrong_size__raises_value_error(fake_server: HTTPServer) -> None:
    """Raise ValueError when the model returns another number of values than its spec says."""
    FakeOllamaHandler.response_body = {"embeddings": [[0.1, 0.2]]}

    with pytest.raises(ValueError, match="wrong size.*Expected=3 Actual=2"):
        make_provider(fake_server).embed_document("hello")


def test_ollama_settings__defaults__point_to_local_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the local Ollama server by default."""
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    assert OllamaSettings().base_url == "http://localhost:11434"


def test_ollama_settings__environment_set__overrides_server_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the server address from the OLLAMA_BASE_URL environment variable."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.0.0.5:11434")

    assert OllamaSettings().base_url == "http://10.0.0.5:11434"


def test_embed_query__server_not_running__raises_unavailable_error_with_address() -> None:
    """Name the address and the model when no Ollama server answers there."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    provider = OllamaEmbeddingProvider(SPEC, OllamaSettings(base_url=f"http://127.0.0.1:{port}"))

    with pytest.raises(OllamaUnavailableError, match=f"Ollama is not available at http://127.0.0.1:{port}") as raised:
        provider.embed_query("rivers")

    assert raised.value.model_id == "test-model"
    assert isinstance(raised.value, ConnectionError)


def test_embed_query__server_lacks_model__raises_missing_model_error_with_pull_command(
    fake_server: HTTPServer,
) -> None:
    """Name the address, the model and the pull command when the server answers that it does not have the model."""
    FakeOllamaHandler.status = 404
    FakeOllamaHandler.response_body = {"error": 'model "test-model:latest" not found, try pulling it first'}
    host, port = fake_server.server_address

    with pytest.raises(OllamaModelMissingError) as raised:
        make_provider(fake_server).embed_query("rivers")

    assert str(raised.value) == (
        f"The Ollama server at http://{host}:{port} does not have the model test-model. "
        "Download it on that server with: ollama pull test-model"
    )
    assert isinstance(raised.value, ResponseError)


def test_embed_query__server_answers_other_error__raises_it_unchanged(fake_server: HTTPServer) -> None:
    """Pass on an error answer that is not about a missing model."""
    FakeOllamaHandler.status = 500
    FakeOllamaHandler.response_body = {"error": "out of memory"}

    with pytest.raises(ResponseError, match="out of memory") as raised:
        make_provider(fake_server).embed_query("rivers")

    assert not isinstance(raised.value, OllamaModelMissingError)
