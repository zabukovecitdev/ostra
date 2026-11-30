class OllamaUnavailableError(ConnectionError):
    """Report that the Ollama server of an embedding model does not answer.

    It is a ConnectionError, so that code that handles a lost connection handles it too.
    """

    def __init__(self, base_url: str, model_id: str) -> None:
        super().__init__(
            f"Ollama is not available at {base_url}. The model {model_id} runs on Ollama. "
            "Start Ollama on that machine, or set ollama_base_url in the config file (or the OLLAMA_BASE_URL "
            "environment variable) to the address of a running Ollama server."
        )
        self.base_url = base_url
        self.model_id = model_id
