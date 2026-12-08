from typing import Never

import pytest

from ostra.cli import entry_point, main


def test_run__keyboard_interrupt__prints_stopped_and_exits_with_130(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """End with a short message and status 130 instead of a traceback when the user presses Ctrl-C."""

    def interrupted(argv: list[str] | None = None) -> Never:
        raise KeyboardInterrupt

    monkeypatch.setattr(main, "main", interrupted)

    with pytest.raises(SystemExit) as raised:
        entry_point.run(["status"])

    assert raised.value.code == 130
    assert capsys.readouterr().err == "\nStopped.\n"


def test_run__command__runs_main_with_the_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass the command line arguments to main."""
    calls: list[list[str] | None] = []
    monkeypatch.setattr(main, "main", calls.append)

    entry_point.run(["status", "--json"])

    assert calls == [["status", "--json"]]
