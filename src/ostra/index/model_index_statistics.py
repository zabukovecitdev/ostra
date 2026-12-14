from dataclasses import dataclass


@dataclass(frozen=True)
class ModelIndexStatistics:
    """Hold the size of the index of one embedding model.

    Attributes:
        model_id: The embedding model of the index.
        files: The number of files with at least one stored chunk.
        chunks: The number of stored chunks.
        last_indexed: When the newest chunk was stored, in UTC as "YYYY-MM-DD HH:MM:SS", or None when the index is
            empty.
    """

    model_id: str
    files: int
    chunks: int
    last_indexed: str | None
