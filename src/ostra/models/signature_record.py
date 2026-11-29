from dataclasses import dataclass


@dataclass(frozen=True)
class SignatureRecord:
    """Hold the MinHash signature of one stored chunk.

    A chunk that was stored before near-duplicate detection existed has no signature. Then the record holds the
    text of the chunk, so that the signature can be computed.
    """

    document_id: str
    digest: str
    signature: bytes | None
    text: str | None = None
