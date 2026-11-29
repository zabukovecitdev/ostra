from enum import Enum


class EmbeddingProviderName(Enum):
    """The services that can create the embeddings."""

    FASTEMBED = "fastembed"
    """Runs the model in the ostra process on the CPU. The model downloads once on first use."""
    OLLAMA = "ollama"
    """Sends the text to an Ollama server."""
