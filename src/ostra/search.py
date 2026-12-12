from collections.abc import Callable

from ostra.embedding.postprocessing import process_embedding
from ostra.embedding.providers.base import EmbeddingProvider
from ostra.embedding.vector import Vector
from ostra.storage.model_index import ChunkSearchIndex
from ostra.storage.records import ChunkMatch


class ChunkSearchService:
    """Find the stored chunks that are closest in meaning to a query text.

    With the binary search on, the index takes candidates by the binary quantized vectors and reranks them by the
    full vectors. Off, it compares the query with every full vector. The query vector goes through
    process_embedding first, the same as the stored chunk vectors.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        model_index: ChunkSearchIndex,
        binary_search: bool = True,
        process_embedding: Callable[[Vector], Vector] = process_embedding,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._model_index = model_index
        self._binary_search = binary_search
        self._process_embedding = process_embedding

    def search(self, query: str, limit: int, max_distance: float | None = None) -> list[ChunkMatch]:
        """Embed the query and return the closest stored chunks.

        Args:
            query: The text to search for.
            limit: The number of chunks to return.
            max_distance: Drop the chunks with a larger cosine distance. None keeps every chunk.

        Returns:
            The closest chunks, nearest first.
        """
        matches = self._model_index.search(
            query=self._process_embedding(self._embedding_provider.embed_query(query)),
            limit=limit,
            binary_search=self._binary_search,
        )
        if max_distance is None:
            return matches

        return [match for match in matches if match.distance <= max_distance]
