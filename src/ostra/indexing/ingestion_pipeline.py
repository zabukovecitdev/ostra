from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import PurePath
from typing import TYPE_CHECKING

from ostra.documents.document import Document
from ostra.documents.document_record import DocumentRecord
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.index.model_index import ChunkWriteIndex
from ostra.indexing.chunk_normalization import normalize_chunk
from ostra.indexing.embedded_chunk import EmbeddedChunk
from ostra.indexing.near_duplicate_chunk import NearDuplicateChunk
from ostra.indexing.near_duplicate_detector import NearDuplicateDetector, signature_to_bytes
from ostra.indexing.processed_document import ProcessedDocument
from ostra.splitting.splitter_registry import SplitterRegistry
from ostra.utils.hashing import hash_text

if TYPE_CHECKING:
    from datasketch import MinHash


class IngestionPipeline:
    """Chunk, embed and store documents, and skip the chunks that a previous run already processed.

    With a near-duplicate detector, a new chunk that is almost the same as a stored chunk of another document is
    skipped too. The pipeline knows nothing about the origin of a document. It picks the splitter of each document by
    the extension of its ID, such as .md for a file path, and a document ID without one gets the splitter for "".
    """

    def __init__(
        self,
        model_index: ChunkWriteIndex,
        splitters: SplitterRegistry,
        embedding_provider: EmbeddingProvider,
        reindex: bool,
        on_document_processed: Callable[[ProcessedDocument], None] | None = None,
        on_document_started: Callable[[str], None] | None = None,
        detector: NearDuplicateDetector | None = None,
        on_near_duplicate: Callable[[NearDuplicateChunk], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        normalize_chunk: Callable[[str], str] = normalize_chunk,
    ) -> None:
        self._model_index = model_index
        self._splitters = splitters
        self._embedding_provider = embedding_provider
        self._reindex = reindex
        self._on_document_processed = on_document_processed
        self._on_document_started = on_document_started
        self._detector = detector
        self._on_near_duplicate = on_near_duplicate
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
            chunks: The chunks to embed. A chunk without a signature is stored without one.

        Yields:
            One embedded chunk at a time.
        """
        for chunk in chunks:
            yield EmbeddedChunk(
                digest=chunk.digest,
                text=chunk.text,
                embedding=self._embedding_provider.embed_document(chunk.text),
                signature=None if chunk.signature is None else signature_to_bytes(chunk.signature),
            )

    def _process_document(self, document: Document) -> ProcessedDocument:
        """Embed and store each chunk whose digest is not stored, then delete the chunks that are gone.

        A chunk is skipped when its digest is stored for the document, whatever its position.
        When reindex is set, no stored digest is skipped, so every chunk is embedded again.
        A repeated chunk is embedded once.
        A new chunk that is a near-duplicate of a chunk of another document is not embedded and not stored.
        The index saves each chunk when it is embedded, so an interrupted run continues at the next chunk.

        Args:
            document: The document to process.

        Returns:
            The counts of the embedded, removed and skipped chunks of the document.
        """
        stored_digests = set() if self._reindex else self._model_index.stored_digests(document.document_id)
        chunks = self._unique_chunks(document)
        new_chunks = [chunk for chunk in chunks.values() if chunk.digest not in stored_digests]
        new_chunks = self._with_signatures(new_chunks)
        kept_chunks = [chunk for chunk in new_chunks if not self._is_near_duplicate(document, chunk)]
        skipped_digests = {chunk.digest for chunk in new_chunks} - {chunk.digest for chunk in kept_chunks}
        current_digests = chunks.keys() - skipped_digests
        self._model_index.save_document(
            DocumentRecord(document_id=document.document_id, source=document.source, title=document.title),
            self._embed(kept_chunks),
            current_digests=current_digests,
        )
        self._remember(document.document_id, current_digests, kept_chunks)
        return ProcessedDocument(
            document_id=document.document_id,
            embedded_chunks=len(kept_chunks),
            removed_chunks=len(stored_digests - current_digests),
            near_duplicate_chunks=len(skipped_digests),
        )

    def _unique_chunks(self, document: Document) -> dict[str, _Chunk]:
        """Chunk a document with the splitter for the extension of its ID, normalize each chunk, and keep the first
        chunk of each digest.

        A chunk whose normalized text is empty is skipped. The chunk numbers still count it.

        Args:
            document: The document.

        Returns:
            The chunks by digest, in reading order.
        """
        splitter = self._splitters.get(PurePath(document.document_id).suffix)
        chunks: dict[str, _Chunk] = {}
        for number, chunk_text in enumerate(splitter.split_text(document.text), start=1):
            text = self._normalize_chunk(chunk_text)
            if not text:
                continue

            digest = hash_text(text)
            chunks.setdefault(digest, _Chunk(number=number, digest=digest, text=text))

        return chunks

    def _with_signatures(self, chunks: list[_Chunk]) -> list[_Chunk]:
        """Add the MinHash signature to each chunk, when near-duplicate detection is on.

        Args:
            chunks: The new chunks.

        Returns:
            The chunks with their signatures, or the unchanged chunks when the detection is off.
        """
        detector = self._detector
        if detector is None:
            return chunks

        return [replace(chunk, signature=detector.signature(chunk.text)) for chunk in chunks]

    def _is_near_duplicate(self, document: Document, chunk: _Chunk) -> bool:
        """Check a new chunk against the known chunks of the other documents, and report a match.

        Args:
            document: The document of the chunk.
            chunk: The new chunk, with its signature when the detection is on.

        Returns:
            True when the chunk is a near-duplicate and must be skipped.
        """
        if self._detector is None or chunk.signature is None:
            return False

        match = self._detector.find_match(document.document_id, chunk.signature)
        if match is None:
            return False

        if self._on_near_duplicate is not None:
            self._on_near_duplicate(
                NearDuplicateChunk(
                    document_id=document.document_id,
                    chunk_number=chunk.number,
                    text=chunk.text,
                    matched_document_id=match.document_id,
                    similarity=match.similarity,
                )
            )

        return True

    def _remember(self, document_id: str, current_digests: set[str], kept_chunks: list[_Chunk]) -> None:
        """Make the detector match the stored chunks of a document, so that the next documents compare with them.

        Args:
            document_id: The document.
            current_digests: The digests of the chunks that the document has stored now.
            kept_chunks: The new chunks that were stored, with their signatures.
        """
        if self._detector is None:
            return

        self._detector.retain(document_id, current_digests)
        for chunk in kept_chunks:
            if chunk.signature is not None:
                self._detector.add(document_id, chunk.digest, chunk.signature)


@dataclass(frozen=True)
class _Chunk:
    """Hold the first position, the digest, the text and the MinHash signature of a chunk of the processed document.

    The signature is None when near-duplicate detection is off.

    Attributes:
        number: The 1-based position of the first chunk of the document with this text.
        digest: The SHA-256 digest of the chunk text.
        text: The text of the chunk.
        signature: The MinHash signature of the chunk, or None when near-duplicate detection is off.
    """

    number: int
    digest: str
    text: str
    signature: MinHash | None = None
