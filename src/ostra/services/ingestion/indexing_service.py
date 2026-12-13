from collections.abc import Callable
from functools import partial

from ostra.enums.chunking_strategy import ChunkingStrategy
from ostra.models.near_duplicate_chunk import NearDuplicateChunk
from ostra.models.processed_document import ProcessedDocument
from ostra.providers.sources.document_source import DocumentSource
from ostra.repositories.model_index import ChunkSignatureIndex, ChunkWriteIndex
from ostra.services.embedding.embedding_model import EmbeddingModel
from ostra.services.ingestion.chunker_selection import select_chunker
from ostra.services.ingestion.ingestion_pipeline import IngestionPipeline
from ostra.services.ingestion.ingestion_runner import run_ingestion
from ostra.services.ingestion.near_duplicate_detector import NearDuplicateDetector


def build_detector(model_index: ChunkSignatureIndex, threshold: float) -> NearDuplicateDetector:
    """Build a near-duplicate detector that knows the stored chunks of an index.

    The chunks that were stored before near-duplicate detection existed get their signature computed and stored
    now, once.

    Args:
        model_index: The index whose stored chunks the new chunks are compared with.
        threshold: The lowest estimated similarity that counts as a near-duplicate, from 0 to 1.

    Returns:
        The detector.
    """
    detector = NearDuplicateDetector(threshold)
    computed = detector.load(model_index.signature_records())
    if computed:
        model_index.save_signatures(computed)

    return detector


def run_indexing(
    chunk_size_tokens: int | None,
    chunk_overlap_tokens: int,
    model_index: ChunkWriteIndex,
    embedding_model: EmbeddingModel,
    sources: list[DocumentSource],
    reindex: bool = False,
    on_document_processed: Callable[[ProcessedDocument], None] | None = None,
    on_document_started: Callable[[str], None] | None = None,
    detector: NearDuplicateDetector | None = None,
    on_near_duplicate: Callable[[NearDuplicateChunk], None] | None = None,
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.WORDS,
) -> int:
    """Read the documents of every source and embed and store their chunks.

    Args:
        chunk_size_tokens: The chunk size in tokens. None means the default chunk size of the model.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        model_index: The index that stores the chunks of the embedding model.
        embedding_model: The embedding model and its tokenizer.
        sources: The sources whose documents are indexed, in order.
        reindex: Embed every chunk again, including chunks that are already stored.
        on_document_processed: Callback that receives what each processed document changed.
        on_document_started: Callback that receives the ID of each document before it is processed.
        detector: The near-duplicate detector, loaded with the stored chunks. None turns the detection off.
        on_near_duplicate: Callback that receives each new chunk that is skipped as a near-duplicate.
        chunking_strategy: How a file that is not Markdown is split into chunks.

    Returns:
        The number of documents that were processed.
    """
    pipeline = build_pipeline(
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        model_index=model_index,
        embedding_model=embedding_model,
        reindex=reindex,
        on_document_processed=on_document_processed,
        on_document_started=on_document_started,
        detector=detector,
        on_near_duplicate=on_near_duplicate,
        chunking_strategy=chunking_strategy,
    )
    return sum(run_ingestion(source, pipeline) for source in sources)


def build_pipeline(
    chunk_size_tokens: int | None,
    chunk_overlap_tokens: int,
    model_index: ChunkWriteIndex,
    embedding_model: EmbeddingModel,
    reindex: bool = False,
    on_document_processed: Callable[[ProcessedDocument], None] | None = None,
    on_document_started: Callable[[str], None] | None = None,
    detector: NearDuplicateDetector | None = None,
    on_near_duplicate: Callable[[NearDuplicateChunk], None] | None = None,
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.WORDS,
) -> IngestionPipeline:
    """Build the pipeline that chunks, embeds and stores documents.

    Args:
        chunk_size_tokens: The chunk size in tokens. None means the default chunk size of the model.
        chunk_overlap_tokens: The number of tokens that two neighbor chunks share.
        model_index: The index that stores the chunks of the embedding model.
        embedding_model: The embedding model and its tokenizer.
        reindex: Embed every chunk again, including chunks that are already stored.
        on_document_processed: Callback that receives what each processed document changed.
        on_document_started: Callback that receives the ID of each document before it is processed.
        detector: The near-duplicate detector, loaded with the stored chunks. None turns the detection off.
        on_near_duplicate: Callback that receives each new chunk that is skipped as a near-duplicate.
        chunking_strategy: How a file that is not Markdown is split into chunks.

    Returns:
        The ingestion pipeline.
    """
    return IngestionPipeline(
        model_index=model_index,
        select_chunker=partial(
            select_chunker,
            chunk_size_tokens=embedding_model.chunk_size_tokens(chunk_size_tokens),
            chunk_overlap_tokens=chunk_overlap_tokens,
            tokenizer=embedding_model.tokenizer,
            strategy=chunking_strategy,
        ),
        embedding_provider=embedding_model.provider,
        reindex=reindex,
        on_document_processed=on_document_processed,
        on_document_started=on_document_started,
        detector=detector,
        on_near_duplicate=on_near_duplicate,
    )
