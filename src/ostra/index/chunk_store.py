from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from ostra.embedding.embedding_model_spec import EmbeddingModelSpec
from ostra.index.model_index import ModelIndex


class ChunkStore(ABC):
    """Define the interface of a database that keeps the chunks of each embedding model apart.

    A store is a context manager that closes its connections at the end of the block. It opens them again on the next
    use, so a store can be used in several blocks, one after the other.
    """

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @abstractmethod
    def model_index(self, spec: EmbeddingModelSpec, create: bool) -> ModelIndex:
        """Return the index of an embedding model, and create it first when asked.

        Args:
            spec: The embedding model.
            create: Create the index of the model when it does not exist.

        Returns:
            The index of the model.

        Raises:
            ModelNotIndexedError: When the model has no index and `create` is False.
            ModelIndexMismatchError: When the stored dimensions or fingerprint differ from the spec.
        """

    @abstractmethod
    def close(self) -> None:
        """Close the connections that the store opened."""
