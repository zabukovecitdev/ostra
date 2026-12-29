from ostra.documents.document_record import DocumentRecord
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.embedding.vector import Vector
from ostra.index.chunk_match import ChunkMatch
from ostra.index.collection import SearchableCollection
from ostra.search.search_result import SearchResult

MAX_FETCHED_CHUNKS = 4096
"""The most chunks that a search reads to fill its results. sqlite-vec accepts no larger number of neighbors."""


class ChunkSearchService:
    """Find the stored chunks that are closest in meaning to a query text, each text once.

    A text that several documents contain is one result that names all of them, so copies do not fill the results.
    With the binary search on, the index takes candidates by the binary quantized vectors and reranks them by the
    full vectors. Off, it compares the query with every full vector.
    """

    def __init__(
        self, embedding_provider: EmbeddingProvider, collection: SearchableCollection, binary_search: bool = True
    ) -> None:
        self._embedding_provider = embedding_provider
        self._collection = collection
        self._binary_search = binary_search

    def search(self, query: str, limit: int, max_distance: float | None = None) -> list[SearchResult]:
        """Embed the query and return the closest chunk texts.

        Args:
            query: The text to search for.
            limit: The number of different chunk texts to return.
            max_distance: Drop the chunks with a larger cosine distance. None keeps every chunk.

        Returns:
            The closest chunk texts with their documents, nearest first.
        """
        matches = self._distinct_matches(self._embedding_provider.embed_query(query), limit)
        matches = _within_distance(matches, max_distance)
        documents = self._collection.documents_by_digest(match.digest for match in matches)
        return [
            SearchResult(
                documents=tuple(documents[match.digest]),
                digest=match.digest,
                text=match.text,
                distance=match.distance,
            )
            for match in matches
        ]

    def search_document(
        self, query: str, document_id: str, limit: int, max_distance: float | None = None
    ) -> list[SearchResult]:
        """Embed the query and return the closest chunk texts of one document.

        Each result names only this document, also when other documents contain the same text.

        Args:
            query: The text to search for.
            document_id: The ID of the document.
            limit: The number of chunk texts to return.
            max_distance: Drop the chunks with a larger cosine distance. None keeps every chunk.

        Returns:
            The closest chunk texts of the document, nearest first.
        """
        matches = self._collection.search_document(self._embedding_provider.embed_query(query), document_id, limit)
        return [
            SearchResult(
                documents=(DocumentRecord(match.document_id, match.source, match.title),),
                digest=match.digest,
                text=match.text,
                distance=match.distance,
            )
            for match in _within_distance(matches, max_distance)
        ]

    def _distinct_matches(self, query: Vector, limit: int) -> list[ChunkMatch]:
        """Return the closest chunks with different texts.

        When copies leave fewer texts than the limit, search again for twice as many chunks, until there are enough
        texts, the index has no more chunks, or MAX_FETCHED_CHUNKS is reached.

        Args:
            query: The embedding vector of the query.
            limit: The number of different texts to return.

        Returns:
            The nearest chunk of each text, nearest first.
        """
        fetched = limit
        while True:
            matches = self._collection.search(query=query, limit=fetched, binary_search=self._binary_search)
            distinct = _first_of_each_digest(matches)
            if len(distinct) >= limit or len(matches) < fetched or fetched >= MAX_FETCHED_CHUNKS:
                return distinct[:limit]

            fetched = min(fetched * 2, MAX_FETCHED_CHUNKS)


def _within_distance(matches: list[ChunkMatch], max_distance: float | None) -> list[ChunkMatch]:
    """Drop the matches with a larger cosine distance than the maximum. None keeps every match."""
    if max_distance is None:
        return matches

    return [match for match in matches if match.distance <= max_distance]


def _first_of_each_digest(matches: list[ChunkMatch]) -> list[ChunkMatch]:
    """Keep the first match of each digest, in order."""
    first: dict[str, ChunkMatch] = {}
    for match in matches:
        first.setdefault(match.digest, match)

    return list(first.values())
