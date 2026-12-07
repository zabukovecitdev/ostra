from ostra.models.chunk_match import ChunkMatch
from ostra.providers.embeddings.embedding_provider import EmbeddingProvider
from ostra.repositories.model_index import ChunkSearchIndex


class ChunkSearchService:
    """Find the stored chunks that are closest in meaning to a query text.

    With the binary search on, the index takes candidates by the binary quantized vectors and reranks them by the
    full vectors. Off, it compares the query with every full vector.
    """

    def __init__(
        self, embedding_provider: EmbeddingProvider, model_index: ChunkSearchIndex, binary_search: bool = True
    ) -> None:
        self._embedding_provider = embedding_provider
        self._model_index = model_index
        self._binary_search = binary_search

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
            query=self._embedding_provider.embed_query(query), limit=limit, binary_search=self._binary_search
        )
        if max_distance is None:
            return matches

        return [match for match in matches if match.distance <= max_distance]
