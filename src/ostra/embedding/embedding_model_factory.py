import os
from collections.abc import Callable, Mapping
from types import MappingProxyType

from ostra.config.app_config import AppConfig
from ostra.config.constants import MODEL_CACHE_DIRECTORY
from ostra.config.ollama_settings import OllamaSettings
from ostra.embedding.embedding_model import EmbeddingModel
from ostra.embedding.embedding_model_registry import get_model_spec
from ostra.embedding.embedding_model_spec import EmbeddingModelSpec
from ostra.embedding.embedding_provider_name import EmbeddingProviderName
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.embedding.providers.fastembed_embedding_provider import FastEmbedEmbeddingProvider
from ostra.embedding.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from ostra.embedding.tokenizers.hugging_face_tokenizer import HuggingFaceTokenizer


def build_embedding_model(config: AppConfig, model_id: str | None = None) -> EmbeddingModel:
    """Build the embedding model that the config file selects, or the model that is named.

    The model decides the provider: each model in the registry names the service that runs it.

    Args:
        config: The application settings.
        model_id: The ID of the model to build. None means the model of the config file.

    Returns:
        The embedding model with its provider and tokenizer.

    Raises:
        ValueError: When the provider or the model is not supported.
    """
    spec = get_model_spec(model_id or config.embedding_model)
    build_provider = PROVIDER_BUILDERS.get(spec.provider)
    if build_provider is None:
        raise ValueError(f"Embedding provider is not supported. Provider={spec.provider.value}")

    return EmbeddingModel(
        spec=spec,
        provider=build_provider(spec, config),
        tokenizer=HuggingFaceTokenizer(spec.tokenizer_file),
    )


def ollama_base_url(config: AppConfig) -> str:
    """Return the address of the Ollama server: from the config file, else OLLAMA_BASE_URL, else the local default.

    Args:
        config: The application settings.

    Returns:
        The server address.
    """
    return config.ollama_base_url or OllamaSettings().base_url


def ollama_settings(config: AppConfig) -> OllamaSettings:
    """Build the Ollama settings from the config file and the environment.

    The server address in the config file wins over the OLLAMA_BASE_URL environment variable.

    Args:
        config: The application settings.

    Returns:
        The Ollama server address.

    Raises:
        ValueError: When the OLLAMA_MODEL environment variable is set. The model comes from the config file.
    """
    if "OLLAMA_MODEL" in os.environ:
        raise ValueError(
            "The OLLAMA_MODEL environment variable is not used any more. "
            "Set embedding_model in the config file, or use the --model option."
        )

    return OllamaSettings(base_url=ollama_base_url(config))


def _build_ollama_provider(spec: EmbeddingModelSpec, config: AppConfig) -> EmbeddingProvider:
    """Build the provider that sends the texts to an Ollama server.

    Args:
        spec: The embedding model.
        config: The application settings.

    Returns:
        The Ollama embedding provider.
    """
    return OllamaEmbeddingProvider(spec, ollama_settings(config))


def _build_fastembed_provider(spec: EmbeddingModelSpec, config: AppConfig) -> EmbeddingProvider:
    """Build the provider that runs the model in the ostra process.

    Args:
        spec: The embedding model.
        config: The application settings. The provider needs none of them.

    Returns:
        The FastEmbed embedding provider.
    """
    return FastEmbedEmbeddingProvider(spec, MODEL_CACHE_DIRECTORY)


PROVIDER_BUILDERS: Mapping[EmbeddingProviderName, Callable[[EmbeddingModelSpec, AppConfig], EmbeddingProvider]] = (
    MappingProxyType(
        {
            EmbeddingProviderName.FASTEMBED: _build_fastembed_provider,
            EmbeddingProviderName.OLLAMA: _build_ollama_provider,
        }
    )
)
"""A new provider is one new builder here and one new name in EmbeddingProviderName."""
