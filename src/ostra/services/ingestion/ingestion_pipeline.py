from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ostra.models.document import Document
from ostra.models.document_record import DocumentRecord
from ostra.models.embedded_chunk import EmbeddedChunk
from ostra.models.near_duplicate_chunk import NearDuplicateChunk
from ostra.providers.embeddings.embedding_provider import EmbeddingProvider
from ostra.repositories.model_index import ChunkWriteIndex
from ostra.services.ingestion.near_duplicate_detector import NearDuplicateDetector, signature_to_bytes
from ostra.services.ingestion.text_chunker import TextChunker
from ostra.utils.hashing import hash_text

if TYPE_CHECKING:
    from datasketch import MinHash


@dataclass(frozen=True)
class _Chunk:
    """Hold the first position, the digest and the text of a chunk of the document that is processed."""

    number: int
    digest: str
    text: str


class IngestionPipeline:
    """Chunk, embed and store documents, and skip the chunks that a previous run already processed.

    With a near-duplicate detector, a new chunk that is almost the same as a stored chunk of another document is
    skipped too. The pipeline knows nothing about the origin of a document.
    """

    def __init__(
        self,
        model_index: ChunkWriteIndex,
        chunker: TextChunker,
        embedding_provider: EmbeddingProvider,
        reindex: bool,
        on_document_processed: Callable[[str], None] | None = None,
        on_document_started: Callable[[str], None] | None = None,
        detector: NearDuplicateDetector | None = None,
        on_near_duplicate: Callable[[NearDuplicateChunk], None] | None = None,
    ) -> None:
        self._model_index = model_index
        self._chunker = chunker
        self._embedding_provider = embedding_provider
        self._reindex = reindex
        self._on_document_processed = on_document_processed
        self._on_document_started = on_document_started
        self._detector = detector
        self._on_near_duplicate = on_near_duplicate

    def process_documents(self, documents: Iterable[Document]) -> int:
        """Process each document, one at a time, in the order that the iterable gives them.

        Call the on_document_started callback before each document and the on_document_processed callback after it,
        with the document ID, when they are set.

        Args:
            documents: The documents to process.

        Returns:
            The number of documents that were processed.
        """
        processed = 0
        for document in documents:
            if self._on_document_started is not None:
                self._on_document_started(document.document_id)
            self._process_document(document)
            if self._on_document_processed is not None:
                self._on_document_processed(document.document_id)
            processed += 1

        return processed

    def _process_document(self, document: Document) -> None:
        """Embed and store each chunk whose digest is not stored, then delete the chunks that are gone.

        A chunk is skipped when its digest is stored for the document, whatever its position.
        When reindex is set, no stored digest is skipped, so every chunk is embedded again.
        A repeated chunk is embedded once.
        A new chunk that is a near-duplicate of a chunk of another document is not embedded and not stored.
        The index saves each chunk when it is embedded, so an interrupted run continues at the next chunk.

        Args:
            document: The document to process.
        """
        stored_digests = set() if self._reindex else self._model_index.stored_digests(document.document_id)
        chunks = self._unique_chunks(document)
        new_chunks = [chunk for chunk in chunks.values() if chunk.digest not in stored_digests]
        signatures = self._signatures(new_chunks)
        kept_chunks = [chunk for chunk in new_chunks if not self._is_near_duplicate(document, chunk, signatures)]
        skipped_digests = {chunk.digest for chunk in new_chunks} - {chunk.digest for chunk in kept_chunks}
        current_digests = chunks.keys() - skipped_digests
        self._model_index.save_document(
            DocumentRecord(document_id=document.document_id, source=document.source, title=document.title),
            self._embed(kept_chunks, signatures),
            current_digests=current_digests,
        )
        self._remember(document.document_id, current_digests, kept_chunks, signatures)

    def _unique_chunks(self, document: Document) -> dict[str, _Chunk]:
        """Chunk a document and keep the first chunk of each digest.

        Args:
            document: The document.

        Returns:
            The chunks by digest, in reading order.
        """
        chunks: dict[str, _Chunk] = {}
        for number, text in enumerate(self._chunker.stream_chunks(iter(document.text.split())), start=1):
            digest = hash_text(text)
            chunks.setdefault(digest, _Chunk(number=number, digest=digest, text=text))

        return chunks

    def _signatures(self, chunks: list[_Chunk]) -> dict[str, MinHash]:
        """Compute the MinHash signature of each chunk, when near-duplicate detection is on.

        Args:
            chunks: The new chunks.

        Returns:
            The signatures by digest. Empty when the detection is off.
        """
        if self._detector is None:
            return {}

        return {chunk.digest: self._detector.signature(chunk.text) for chunk in chunks}

    def _is_near_duplicate(self, document: Document, chunk: _Chunk, signatures: dict[str, MinHash]) -> bool:
        """Check a new chunk against the known chunks of the other documents, and report a match.

        Args:
            document: The document of the chunk.
            chunk: The new chunk.
            signatures: The signatures of the new chunks by digest.

        Returns:
            True when the chunk is a near-duplicate and must be skipped.
        """
        if self._detector is None:
            return False

        match = self._detector.find_match(document.document_id, signatures[chunk.digest])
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

    def _embed(self, chunks: list[_Chunk], signatures: dict[str, MinHash]) -> Iterator[EmbeddedChunk]:
        """Embed the chunks one at a time, in order.

        Args:
            chunks: The chunks to embed.
            signatures: The signatures by digest. A chunk without a signature is stored without one.

        Yields:
            One embedded chunk at a time.
        """
        for chunk in chunks:
            signature = signatures.get(chunk.digest)
            yield EmbeddedChunk(
                digest=chunk.digest,
                text=chunk.text,
                embedding=self._embedding_provider.embed_document(chunk.text),
                signature=None if signature is None else signature_to_bytes(signature),
            )

    def _remember(
        self, document_id: str, current_digests: set[str], kept_chunks: list[_Chunk], signatures: dict[str, MinHash]
    ) -> None:
        """Make the detector match the stored chunks of a document, so that the next documents compare with them.

        Args:
            document_id: The document.
            current_digests: The digests of the chunks that the document has stored now.
            kept_chunks: The new chunks that were stored.
            signatures: The signatures of the new chunks by digest.
        """
        if self._detector is None:
            return

        self._detector.retain(document_id, current_digests)
        for chunk in kept_chunks:
            self._detector.add(document_id, chunk.digest, signatures[chunk.digest])
