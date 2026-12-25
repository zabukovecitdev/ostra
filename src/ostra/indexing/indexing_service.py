from collections.abc import Callable

from ostra.documents.document_source import DocumentSource
from ostra.embedding.embedding_model import EmbeddingModel
from ostra.index.collection import WritableCollection
from ostra.indexing.ingestion_pipeline import IngestionPipeline
from ostra.indexing.ingestion_runner import run_ingestion
from ostra.indexing.processed_document import ProcessedDocument
from ostra.splitting.chunking_strategy import ChunkingStrategy
from ostra.splitting.splitter_factory import build_splitters


def run_indexing(
    chunk_size_tokens: int | None,
    chunk_overlap_tokens: int,
    collection: WritableCollection,
    embedding_model: EmbeddingModel,
    sources: list[DocumentSource],
    reindex: bool = False,
    on_document_processed: Callable[[ProcessedDocument], None] | None = None,
    on_document_started: Callable[[str], None] | None = None,
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.WORDS,
    should_stop: Callable[[], bool] | None = None,
) -> int:
    """Read the documents of every source and embed and store their chunks.

    Args:
        chunk_size_tokens: The chunk size in tokens. None means the default chunk size of the model.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        collection: The collection that stores the chunks of the embedding model.
        embedding_model: The embedding model and its tokenizer.
        sources: The sources whose documents are indexed, in order.
        reindex: Embed every chunk again, including chunks that are already stored.
        on_document_processed: Callback that receives what each processed document changed.
        on_document_started: Callback that receives the ID of each document before it is processed.
        chunking_strategy: How a file that is not Markdown is split into chunks.
        should_stop: Asked before each document. When it returns True, no further document is processed.

    Returns:
        The number of documents that were processed.
    """
    pipeline = build_pipeline(
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        collection=collection,
        embedding_model=embedding_model,
        reindex=reindex,
        on_document_processed=on_document_processed,
        on_document_started=on_document_started,
        chunking_strategy=chunking_strategy,
        should_stop=should_stop,
    )
    return sum(run_ingestion(source, pipeline) for source in sources)


def build_pipeline(
    chunk_size_tokens: int | None,
    chunk_overlap_tokens: int,
    collection: WritableCollection,
    embedding_model: EmbeddingModel,
    reindex: bool = False,
    on_document_processed: Callable[[ProcessedDocument], None] | None = None,
    on_document_started: Callable[[str], None] | None = None,
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.WORDS,
    should_stop: Callable[[], bool] | None = None,
) -> IngestionPipeline:
    """Build the pipeline that chunks, embeds and stores documents.

    Args:
        chunk_size_tokens: The chunk size in tokens. None means the default chunk size of the model.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        collection: The collection that stores the chunks of the embedding model.
        embedding_model: The embedding model and its tokenizer.
        reindex: Embed every chunk again, including chunks that are already stored.
        on_document_processed: Callback that receives what each processed document changed.
        on_document_started: Callback that receives the ID of each document before it is processed.
        chunking_strategy: How a file that is not Markdown is split into chunks.
        should_stop: Asked before each document. When it returns True, no further document is processed.

    Returns:
        The ingestion pipeline.
    """
    return IngestionPipeline(
        collection=collection,
        splitters=build_splitters(
            chunk_size_tokens=embedding_model.chunk_size_tokens(chunk_size_tokens),
            chunk_overlap_tokens=chunk_overlap_tokens,
            tokenizer=embedding_model.tokenizer,
            strategy=chunking_strategy,
        ),
        embedding_provider=embedding_model.provider,
        reindex=reindex,
        on_document_processed=on_document_processed,
        on_document_started=on_document_started,
        should_stop=should_stop,
    )
