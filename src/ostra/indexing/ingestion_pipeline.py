from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import PurePath

from ostra.documents.document import Document
from ostra.documents.document_record import DocumentRecord
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.index.model_index import ChunkWriteIndex
from ostra.indexing.chunk_normalization import normalize_chunk
from ostra.indexing.embedded_chunk import EmbeddedChunk
from ostra.indexing.processed_document import ProcessedDocument
from ostra.splitting.splitter_registry import SplitterRegistry
from ostra.utils.hashing import hash_text


class IngestionPipeline:
    """Chunk, embed and store documents, and skip the chunks that a previous run already processed.

    The pipeline knows nothing about the origin of a document. It picks the splitter of each document by the extension
    of its ID, such as .md for a file path, and a document ID without one gets the splitter for "".
    """

    def __init__(
        self,
        model_index: ChunkWriteIndex,
        splitters: SplitterRegistry,
        embedding_provider: EmbeddingProvider,
        reindex: bool,
        on_document_processed: Callable[[ProcessedDocument], None] | None = None,
        on_document_started: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        normalize_chunk: Callable[[str], str] = normalize_chunk,
    ) -> None:
        self._model_index = model_index
        self._splitters = splitters
        self._embedding_provider = embedding_provider
        self._reindex = reindex
        self._on_document_processed = on_document_processed
        self._on_document_started = on_document_started
        self._should_stop = should_stop
        self._normalize_chunk = normalize_chunk

    def process_documents(self, documents: Iterable[Document]) -> int:
        """Process each document, one at a time, in the order that the iterable gives them.

        Call the on_document_started callback with the document ID before each document, and the
        on_document_processed callback with what the document changed after it, when they are set. When should_stop
        is set and returns True before a document, stop there, so that the documents processed so far stay stored.

        Args:
            documents: The documents to process.

        Returns:
            The number of documents that were processed.
        """
        processed = 0
        for document in documents:
            if self._should_stop is not None and self._should_stop():
                break
            if self._on_document_started is not None:
                self._on_document_started(document.document_id)
            result = self._process_document(document)
            if self._on_document_processed is not None:
                self._on_document_processed(result)
            processed += 1

        return processed

    def _embed(self, chunks: list[_Chunk]) -> Iterator[EmbeddedChunk]:
        """Embed the chunks one at a time, in order.

        Args:
            chunks: The chunks to embed.

        Yields:
            One embedded chunk at a time.
        """
        for chunk in chunks:
            embedding = self._embedding_provider.embed_document(chunk.text)
            yield EmbeddedChunk(digest=chunk.digest, text=chunk.text, embedding=embedding)

    def _process_document(self, document: Document) -> ProcessedDocument:
        """Embed and store each chunk whose digest is not stored, then delete the chunks that are gone.

        A chunk is skipped when its digest is stored for the document, whatever its position.
        When reindex is set, no stored digest is skipped, so every chunk is embedded again.
        A repeated chunk is embedded once.
        The index saves each chunk when it is embedded, so an interrupted run continues at the next chunk.

        Args:
            document: The document to process.

        Returns:
            The counts of the embedded and removed chunks of the document.
        """
        stored_digests = set() if self._reindex else self._model_index.stored_digests(document.document_id)
        chunks = self._unique_chunks(document)
        new_chunks = [chunk for chunk in chunks.values() if chunk.digest not in stored_digests]
        self._model_index.save_document(
            DocumentRecord(document_id=document.document_id, source=document.source, title=document.title),
            self._embed(new_chunks),
            current_digests=chunks.keys(),
        )
        return ProcessedDocument(
            document_id=document.document_id,
            embedded_chunks=len(new_chunks),
            removed_chunks=len(stored_digests - chunks.keys()),
        )

    def _unique_chunks(self, document: Document) -> dict[str, _Chunk]:
        """Chunk a document with the splitter for the extension of its ID, normalize each chunk, and keep the first
        chunk of each digest.

        A chunk whose normalized text is empty is skipped.

        Args:
            document: The document.

        Returns:
            The chunks by digest, in reading order.
        """
        splitter = self._splitters.get(PurePath(document.document_id).suffix)
        texts = (self._normalize_chunk(chunk_text) for chunk_text in splitter.split_text(document.text))
        chunks = [_Chunk(digest=hash_text(text), text=text) for text in texts if text]
        return {chunk.digest: chunk for chunk in chunks}


@dataclass(frozen=True)
class _Chunk:
    """Hold the digest and the text of a chunk of the processed document.

    Attributes:
        digest: The SHA-256 digest of the chunk text.
        text: The text of the chunk.
    """

    digest: str
    text: str
