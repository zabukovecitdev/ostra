import _thread
import signal
import sys
import threading
from collections.abc import Callable
from types import FrameType, TracebackType
from typing import Self

STOP_TIMEOUT_SECONDS = 30.0
"""How long a stop waits for the current file before it stops at once."""

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
"""The signals that ask for a stop: Ctrl-C, and SIGTERM from kill, systemd or Docker. SIGKILL cannot be caught."""

SignalHandler = Callable[[int, FrameType | None], object] | int | None
"""A signal handler as signal.signal returns it: a function, SIG_DFL or SIG_IGN, or None for a handler not set from
Python."""

STOPPING_MESSAGE = "Stopping after the current file (at most {seconds:.0f} s). Press Ctrl-C again to stop now."
"""The line that the first signal prints."""


class GracefulStop:
    """Turn the first Ctrl-C or SIGTERM into a request to stop after the current file, with a time limit.

    The indexing checks `requested` before each file. A second signal stops at once with KeyboardInterrupt, and so
    does the end of the time limit, which a timer thread raises in the main thread as if Ctrl-C was pressed again.
    The handlers apply only inside the with block, and the previous handlers come back after it. Signals are only
    received by the main thread, so the block must run there.

    Attributes:
        signal_number: The signal that asked for the stop, or None while none came.
    """

    signal_number: int | None

    def __init__(self, timeout_seconds: float = STOP_TIMEOUT_SECONDS) -> None:
        """Prepare the handlers without installing them.

        Args:
            timeout_seconds: How long to wait for the current file after the first signal.
        """
        self.signal_number = None
        self._timeout_seconds = timeout_seconds
        self._previous_handlers: list[tuple[signal.Signals, SignalHandler]] = []
        self._timer: threading.Timer | None = None

    def __enter__(self) -> Self:
        self._previous_handlers = [(number, signal.signal(number, self._handle)) for number in STOP_SIGNALS]
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._timer is not None:
            self._timer.cancel()
        for number, handler in self._previous_handlers:
            signal.signal(number, handler)

    @property
    def requested(self) -> bool:
        """Return True when a signal asked for a stop."""
        return self.signal_number is not None

    @property
    def exit_status(self) -> int:
        """Return the exit status that shells report for the signal: 128 plus its number, such as 143 for SIGTERM."""
        return 128 + (self.signal_number or signal.SIGINT)

    def _handle(self, signal_number: int, frame: FrameType | None) -> None:
        """Ask for a stop on the first signal and start the time limit. Stop at once on the next one.

        Raises:
            KeyboardInterrupt: On the second signal, or when the time limit ends.
        """
        if self.requested:
            raise KeyboardInterrupt

        self.signal_number = signal_number
        print(f"\n{STOPPING_MESSAGE.format(seconds=self._timeout_seconds)}", file=sys.stderr)
        self._timer = threading.Timer(self._timeout_seconds, _thread.interrupt_main)
        self._timer.daemon = True
        self._timer.start()
