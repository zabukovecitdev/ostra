from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from ostra.embedding.embedding_model_spec import EmbeddingModelSpec
from ostra.index.collection import Collection


class VectorStore(ABC):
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
    def collection(self, spec: EmbeddingModelSpec, create: bool) -> Collection:
        """Return the collection of an embedding model, and create it first when asked.

        Args:
            spec: The embedding model.
            create: Create the collection of the model when it does not exist.

        Returns:
            The collection of the model.

        Raises:
            ModelNotIndexedError: When the model has no collection and `create` is False.
            CollectionMismatchError: When the stored dimensions or fingerprint differ from the spec.
        """

    @abstractmethod
    def close(self) -> None:
        """Close the connections that the store opened."""
