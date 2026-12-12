import hashlib
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Vector:
    """Hold an embedding vector together with the ID of the model that made it.

    A store refuses a vector of another model, so vectors of two models never mix.

    Attributes:
        model_id: The ID of the embedding model that made the vector.
        values: The values of the vector, one per dimension of the model.
    """

    model_id: str
    values: tuple[float, ...]


class EmbeddingProviderName(Enum):
    """The services that can create the embeddings."""

    FASTEMBED = "fastembed"
    """Runs the model in the ostra process on the CPU. The model downloads once on first use."""
    OLLAMA = "ollama"
    """Sends the text to an Ollama server."""


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Describe one embedding model.

    The model ID is the identity that the stored index keeps. A change that alters the vectors needs a new
    model ID.

    Attributes:
        model_id: The ID that the config names the model by and that the stored index keeps.
        provider: The provider that runs the model.
        provider_model: The name of the model at its provider, such as the Ollama tag or the Hugging Face repository.
        dimensions: The number of values in each vector of the model.
        max_tokens: The most tokens that the model reads from one text.
        special_tokens: The tokens that the model adds to each text, such as [CLS] and [SEP], which a chunk must leave
            room for.
        default_chunk_size_tokens: The chunk size used when the config does not set one.
        tokenizer_file: The tokenizer file of the model, relative to the bundled tokenizer data folder.
        query_prefix: Text put before a search query before it is embedded.
        document_prefix: Text put before a chunk before it is embedded.
    """

    model_id: str
    provider: EmbeddingProviderName
    provider_model: str
    dimensions: int
    max_tokens: int
    special_tokens: int
    default_chunk_size_tokens: int
    tokenizer_file: str
    query_prefix: str = ""
    document_prefix: str = ""

    @property
    def fingerprint(self) -> str:
        """Return a digest of everything that decides what the stored vectors mean.

        The query prefix is not part of it, because the application creates a query vector fresh for each search.
        The provider is part of it, because two providers can create different vectors from the same weights.
        Ollama models leave out the provider name, so that the indexes that earlier versions wrote stay valid.

        Returns:
            The SHA-256 hex digest of the provider model, the dimensions and the document prefix.
        """
        model = self.provider_model
        if self.provider is not EmbeddingProviderName.OLLAMA:
            model = f"{self.provider.value}:{model}"

        text = f"{model}|{self.dimensions}|{self.document_prefix}"
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
