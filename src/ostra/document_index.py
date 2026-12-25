from collections.abc import Iterable
from typing import TYPE_CHECKING

from ostra.documents.document import Document
from ostra.index.chunk_store import ChunkStore
from ostra.search.search_result import SearchResult

if TYPE_CHECKING:
    from ostra.config.app_config import AppConfig
    from ostra.embedding.embedding_model import EmbeddingModel


class Index:
    """Embed documents into a database and search them.

    The index uses the default settings and the default embedding model. It reads neither the config file nor the
    OSTRA_ environment variables of the command line. The embedding model is loaded on the first use and kept, so
    create one index and reuse it. Use an index from one thread at a time.

    The methods import the indexing and search code only when they run, because it is slow to import and the ostra
    command also imports this module.
    """

    def __init__(self, database: ChunkStore) -> None:
        """Set the database that keeps the embeddings.

        Args:
            database: The database, such as a SqliteChunkStore. The index depends only on the abstract class, so
                another database can take its place.
        """
        self._database = database
        self._loaded: tuple[AppConfig, EmbeddingModel] | None = None

    def embed(self, documents: Iterable[Document]) -> None:
        """Embed and store the new or changed documents.

        A document replaces the stored document with the same ID. A chunk that is already stored is not embedded
        again.

        Args:
            documents: The documents to store. The other stored documents stay as they are.
        """
        from ostra.indexing.indexing_service import build_pipeline

        config, embedding_model = self._settings()
        with self._database as store:
            pipeline = build_pipeline(
                chunk_size_tokens=config.chunk_size_tokens,
                chunk_overlap_tokens=config.chunk_overlap_tokens,
                model_index=store.model_index(embedding_model.spec, create=True),
                embedding_model=embedding_model,
                chunking_strategy=config.chunking_strategy,
            )
            pipeline.process_documents(documents)

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """Return the stored chunks that are closest in meaning to a query.

        Args:
            query: The text to search for.
            limit: The number of different chunk texts to return.

        Returns:
            The closest chunk texts with their documents, nearest first.

        Raises:
            RuntimeError: When embed was never called for the database.
        """
        from ostra.search.chunk_search_service import ChunkSearchService

        config, embedding_model = self._settings()
        with self._database as store:
            model_index = store.model_index(embedding_model.spec, create=False)
            return ChunkSearchService(embedding_model.provider, model_index, config.binary_search).search(query, limit)

    def _settings(self) -> tuple[AppConfig, EmbeddingModel]:
        """Return the settings and the embedding model, and build them on the first call."""
        if self._loaded is None:
            from ostra.config.app_config import FileConfig
            from ostra.embedding.embedding_model_factory import build_embedding_model

            config = FileConfig()
            self._loaded = config, build_embedding_model(config)

        return self._loaded
