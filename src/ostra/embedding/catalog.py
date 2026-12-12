import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

DEFAULT_EMBEDDING_MODEL = "potion-multilingual-128m"
"""The default runs in the ostra process on the CPU, so that indexing works right after installation."""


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


POTION_MULTILINGUAL_128M = EmbeddingModelSpec(
    model_id="potion-multilingual-128m",
    provider=EmbeddingProviderName.FASTEMBED,
    provider_model="minishlab/potion-multilingual-128M",
    dimensions=256,
    max_tokens=512,
    special_tokens=0,
    default_chunk_size_tokens=128,
    tokenizer_file="potion-multilingual-128M/tokenizer.json",
)
"""A static model: each token has a fixed vector, and the text vector is their mean. It needs no GPU and embeds hundreds
of chunks per second on a CPU. It supports more than 100 languages. FastEmbed cuts the input at 512 tokens, and the
tokenizer adds no special tokens. The chunk size default is small because the mean of many token vectors blurs a single
fact: in the evals, 128-token chunks raised hit@1 from 77% to 93% against 510-token chunks.
"""

MXBAI_EMBED_LARGE = EmbeddingModelSpec(
    model_id="mxbai-embed-large",
    provider=EmbeddingProviderName.OLLAMA,
    provider_model="mxbai-embed-large:latest",
    dimensions=1024,
    max_tokens=512,
    special_tokens=2,
    default_chunk_size_tokens=510,
    tokenizer_file="mxbai-embed-large-v1/tokenizer.json",
)
"""The model accepts 512 tokens. Two of them are the special tokens [CLS] and [SEP]."""

BGE_M3 = EmbeddingModelSpec(
    model_id="bge-m3",
    provider=EmbeddingProviderName.OLLAMA,
    provider_model="bge-m3:latest",
    dimensions=1024,
    max_tokens=8192,
    special_tokens=2,
    default_chunk_size_tokens=510,
    tokenizer_file="bge-m3/tokenizer.json",
)
"""The model accepts 8192 tokens, and it has the special tokens <s> and </s>. It supports more than 100 languages. The
chunk size default is the same as for mxbai-embed-large, so that the results of both models compare fairly.
"""

EMBEDDING_MODELS: Mapping[str, EmbeddingModelSpec] = MappingProxyType(
    {spec.model_id: spec for spec in (POTION_MULTILINGUAL_128M, MXBAI_EMBED_LARGE, BGE_M3)}
)
"""The supported embedding models, by model ID."""


def get_model_spec(model_id: str) -> EmbeddingModelSpec:
    """Return the description of a supported embedding model.

    Args:
        model_id: The ID of the model.

    Returns:
        The spec of the model.

    Raises:
        ValueError: When the model is not supported. The message lists the supported IDs.
    """
    try:
        return EMBEDDING_MODELS[model_id]
    except KeyError as error:
        supported = ", ".join(EMBEDDING_MODELS)
        raise ValueError(
            f"Embedding model is not supported. Model={model_id}. Supported models: {supported}"
        ) from error
