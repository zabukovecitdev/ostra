from dataclasses import dataclass


@dataclass(frozen=True)
class SignatureRecord:
    """Hold the MinHash signature of one stored chunk.

    A chunk that was stored before near-duplicate detection existed has no signature. Then the record holds the
    text of the chunk, so that the signature can be computed.

    Attributes:
        document_id: The ID of the document of the chunk.
        digest: The SHA-256 digest of the chunk text.
        signature: The serialized MinHash signature, or None when the chunk was stored without one.
        text: The text of the chunk when it has no signature, otherwise None.
    """

    document_id: str
    digest: str
    signature: bytes | None
    text: str | None = None
