from ollama import ResponseError


class OllamaModelMissingError(ResponseError):
    """Report that the Ollama server answers but does not have the model.

    It is a ResponseError with status 404, so that code that handles an Ollama error response handles it too.
    """

    def __init__(self, base_url: str, model_id: str, pull_command: str) -> None:
        super().__init__(
            f"The Ollama server at {base_url} does not have the model {model_id}. "
            f"Download it on that server with: {pull_command}",
            404,
        )
        self.base_url = base_url
        self.model_id = model_id
        self.pull_command = pull_command

    def __str__(self) -> str:
        """Return the message without the status code that ResponseError appends."""
        return self.error
