from collections import defaultdict
from collections.abc import Iterable, Set
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ostra.config.constants import DEFAULT_NEAR_DUPLICATE_THRESHOLD
from ostra.indexing.signature_record import SignatureRecord

if TYPE_CHECKING:
    from datasketch import MinHash

NUM_PERMUTATIONS = 128
"""Hash functions of a MinHash signature. More make the similarity estimate more precise and the signature larger."""
SHINGLE_WORDS = 3
"""Words of each shingle that a signature is built from."""
MINHASH_SEED = 1
"""Seed of the hash functions, fixed so that the stored signatures stay comparable between runs."""
MINHASH_SCHEME = "affine32"
"""Hash scheme of the MinHash signatures, fixed for the same reason as the seed."""
LSH_THRESHOLD = 0.7
"""Highest similarity at which the LSH index looks for candidates. A lower detector threshold lowers it."""
SIGNATURE_DTYPE = np.dtype("<u4")
"""Type of each hash value of a stored signature: a little-endian unsigned 32-bit integer."""


class NearDuplicateDetector:
    """Find chunks that are almost the same as a known chunk of another document, with MinHash and LSH.

    A signature estimates the Jaccard similarity of the 3-word shingles of two chunks. The LSH index finds the
    candidates without a comparison of every pair. Each known chunk is keyed by its document ID and its digest.

    The seed and the scheme are fixed, so that the signatures stored by one run compare with the signatures of the
    next run.

    The LSH index uses a threshold of 0.7, or the threshold of the detector when it is lower. LSH finds a pair only
    with a probability that grows with its similarity. At a threshold of 0.85, it found only about half of the pairs
    with a similarity of 0.85. At 0.7, it finds about 97 % of them. A lower LSH threshold only adds candidates:
    find_match keeps the candidates whose estimated similarity reaches the threshold of the detector.

    datasketch is imported when a detector or a signature is made, not when this module is imported. It loads scipy,
    which takes time, so ostra search and ostra index with the detection off do not load it.
    """

    def __init__(self, threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD) -> None:
        """Start with no known chunks.

        Args:
            threshold: The lowest estimated similarity that counts as a near-duplicate, from 0 to 1.

        Raises:
            ValueError: When the threshold is not above 0 and at most 1.
        """
        if not 0 < threshold <= 1:
            raise ValueError(f"Threshold must be above 0 and at most 1. Threshold={threshold}")

        from datasketch import MinHashLSH

        self._threshold = threshold
        self._lsh = MinHashLSH(threshold=min(threshold, LSH_THRESHOLD), num_perm=NUM_PERMUTATIONS)
        self._signatures: dict[tuple[str, str], MinHash] = {}
        self._digests_by_document: dict[str, set[str]] = defaultdict(set)

    def signature(self, text: str) -> MinHash:
        """Compute the MinHash signature of the 3-word shingles of a text.

        A text with fewer than 3 words has no shingles. Then the whole text is one shingle, so that only the same
        short text matches it.

        Args:
            text: The text of a chunk.

        Returns:
            The signature.
        """
        signature = _empty_signature()
        signature.update_batch([shingle.encode("utf-8") for shingle in _shingles(text)])
        return signature

    def add(self, document_id: str, digest: str, signature: MinHash) -> None:
        """Make a stored chunk known, or replace its signature.

        Args:
            document_id: The document of the chunk.
            digest: The digest of the chunk.
            signature: The signature of the chunk.
        """
        key = (document_id, digest)
        if key in self._signatures:
            self._lsh.remove(key)

        self._lsh.insert(key, signature)
        self._signatures[key] = signature
        self._digests_by_document[document_id].add(digest)

    def retain(self, document_id: str, digests: Set[str]) -> None:
        """Forget the known chunks of a document whose digest is not in a set, because the index deleted them.

        Args:
            document_id: The document.
            digests: The digests that the document still has.
        """
        known = self._digests_by_document[document_id]
        for digest in known - digests:
            self._lsh.remove((document_id, digest))
            del self._signatures[(document_id, digest)]

        known.intersection_update(digests)

    def load(self, records: Iterable[SignatureRecord]) -> list[SignatureRecord]:
        """Make the stored chunks known, and compute the signatures that are missing.

        Args:
            records: The signatures of the stored chunks. A record without a signature holds the chunk text.

        Returns:
            The records whose signature was computed, so that the caller can store them.
        """
        computed = []
        for record in records:
            signature = self._loaded_signature(record)
            if signature is None:
                continue

            if record.signature is None:
                computed.append(replace(record, signature=signature_to_bytes(signature), text=None))

            self.add(record.document_id, record.digest, signature)

        return computed

    def find_match(self, document_id: str, signature: MinHash) -> SignatureMatch | None:
        """Find the known chunk of another document that is most similar to a signature.

        The chunks of the same document are not candidates. An edited chunk would otherwise match its own older
        version, which is deleted when the document is saved.

        Args:
            document_id: The document of the chunk.
            signature: The signature of the chunk.

        Returns:
            The most similar chunk with an estimated similarity of at least the threshold, or None.
        """
        matches = [
            SignatureMatch(document_id=key[0], digest=key[1], similarity=signature.jaccard(self._signatures[key]))
            for key in self._lsh.query(signature)
            if key[0] != document_id
        ]
        matches = [match for match in matches if match.similarity >= self._threshold]
        return min(matches, key=lambda match: (-match.similarity, match.document_id, match.digest), default=None)

    def _loaded_signature(self, record: SignatureRecord) -> MinHash | None:
        """Read the stored signature of a record, or compute it from the chunk text.

        Args:
            record: The record.

        Returns:
            The signature, or None when the record has neither a usable signature nor a text.
        """
        if record.signature is not None:
            return signature_from_bytes(record.signature)

        if record.text is None:
            return None

        return self.signature(record.text)


@dataclass(frozen=True)
class SignatureMatch:
    """Name the stored chunk that a signature matches, and how similar the two chunks are.

    Attributes:
        document_id: The ID of the document of the matched chunk.
        digest: The digest of the matched chunk.
        similarity: The estimated Jaccard similarity of the two chunks, from 0 to 1.
    """

    document_id: str
    digest: str
    similarity: float


def signature_to_bytes(signature: MinHash) -> bytes:
    """Return the stored form of a signature.

    Args:
        signature: The signature.

    Returns:
        512 bytes: 128 unsigned 32-bit values, little-endian.
    """
    return np.asarray(signature.hashvalues, dtype=SIGNATURE_DTYPE).tobytes()


def signature_from_bytes(data: bytes) -> MinHash | None:
    """Read a signature from its stored form.

    Args:
        data: The stored bytes.

    Returns:
        The signature, or None when the bytes do not hold 128 values.
    """
    if len(data) != NUM_PERMUTATIONS * SIGNATURE_DTYPE.itemsize:
        return None

    from datasketch import MinHash

    return MinHash(
        num_perm=NUM_PERMUTATIONS,
        seed=MINHASH_SEED,
        scheme=MINHASH_SCHEME,
        hashvalues=np.frombuffer(data, dtype=SIGNATURE_DTYPE),
    )


def _empty_signature() -> MinHash:
    """Return a signature with no shingles, with the fixed seed and scheme."""
    from datasketch import MinHash

    return MinHash(num_perm=NUM_PERMUTATIONS, seed=MINHASH_SEED, scheme=MINHASH_SCHEME)


def _shingles(text: str) -> set[str]:
    """Return the 3-word shingles of a text, in lower case.

    Args:
        text: The text.

    Returns:
        The shingles. A text with fewer than 3 words gives the whole text as one shingle.
    """
    words = text.lower().split()
    if len(words) < SHINGLE_WORDS:
        return {" ".join(words)}

    return {" ".join(words[start : start + SHINGLE_WORDS]) for start in range(len(words) - SHINGLE_WORDS + 1)}
