import signal
import time

import pytest

from ostra.cli.graceful_stop import GracefulStop


def test_graceful_stop__first_sigterm__asks_to_stop_and_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    """Turn the first SIGTERM into a stop request with status 143, and tell how to stop at once."""
    with GracefulStop() as stop:
        signal.raise_signal(signal.SIGTERM)

        assert stop.requested
        assert stop.exit_status == 143
    assert "Stopping after the current file (at most 30 s)" in capsys.readouterr().err


def test_graceful_stop__no_signal__does_not_ask_to_stop() -> None:
    """Ask for no stop while no signal came."""
    with GracefulStop() as stop:
        assert not stop.requested


def test_graceful_stop__second_signal__stops_at_once() -> None:
    """Stop at once with KeyboardInterrupt when a second signal comes."""
    with GracefulStop() as stop, pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)
        assert stop.exit_status == 130
        signal.raise_signal(signal.SIGINT)


def test_graceful_stop__time_limit_ends__stops_at_once() -> None:
    """Stop at once with KeyboardInterrupt when the current file takes longer than the time limit."""
    with GracefulStop(timeout_seconds=0.05), pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGTERM)
        for _ in range(500):
            time.sleep(0.01)


def test_graceful_stop__block_ends__restores_the_previous_handlers() -> None:
    """Put the previous handlers back after the block, so that Ctrl-C stops other commands at once."""
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)

    with GracefulStop():
        pass

    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before
