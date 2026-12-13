import logging
import sys
from typing import TextIO


class CurrentStderrHandler(logging.StreamHandler[TextIO]):
    """Write log records to whatever sys.stderr is when the record is written.

    A plain StreamHandler keeps the stream that sys.stderr was when the handler was made. The live progress line of
    ostra index replaces sys.stderr while it runs, so that the log lines print above it instead of through it.
    """

    def __init__(self) -> None:
        logging.Handler.__init__(self)

    @property
    def stream(self) -> TextIO:
        """Return the current sys.stderr."""
        return sys.stderr

    @stream.setter
    def stream(self, value: TextIO) -> None:
        """Ignore a stream that StreamHandler would set, because the stream is always the current sys.stderr."""


def configure_logging() -> None:
    """Log at INFO level to the current stderr, but keep the per-request lines of the HTTP client out of the output."""
    logging.basicConfig(level=logging.INFO, handlers=[CurrentStderrHandler()])
    logging.getLogger("httpx").setLevel(logging.WARNING)
