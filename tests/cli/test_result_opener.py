import subprocess
import threading
from pathlib import Path

import pytest

from ostra.cli import result_opener
from ostra.cli.result_opener import Launcher, QuietLauncher, open_result


class FakeLauncher(Launcher):
    """Record the calls of click.launch and return the given exit codes in order."""

    def __init__(self, *exit_codes: int) -> None:
        self._exit_codes = list(exit_codes)
        self.calls: list[tuple[str, bool]] = []

    def __call__(self, url: str, wait: bool = False, locate: bool = False) -> int:
        self.calls.append((url, locate))
        return self._exit_codes.pop(0) if self._exit_codes else 0


class FakePopen:
    """Stand in for subprocess.Popen and remember the command and its options.

    Attributes:
        calls: The command and the keyword arguments of each process that was started.
    """

    calls: list[tuple[list[str], dict[str, object]]] = []
    waits = 0

    def __init__(self, command: list[str], **kwargs: object) -> None:
        FakePopen.calls.append((command, kwargs))

    def wait(self) -> int:
        FakePopen.waits += 1
        return 3


def missing_xdg_open(command: list[str], **kwargs: object) -> None:
    """Fail like Popen on a computer without xdg-open."""
    raise FileNotFoundError(command[0])


@pytest.fixture
def linux_popen(monkeypatch: pytest.MonkeyPatch) -> type[FakePopen]:
    """Run QuietLauncher as on Linux, with a fake Popen."""
    FakePopen.calls = []
    FakePopen.waits = 0
    monkeypatch.setattr(result_opener.sys, "platform", "linux")
    monkeypatch.setattr(result_opener.subprocess, "Popen", FakePopen)
    return FakePopen


def test_open_result__file_exists__opens_file(tmp_path: Path) -> None:
    """Open the file in its default application."""
    file = tmp_path / "a.md"
    file.write_text("alpha")
    launch = FakeLauncher(0)

    message = open_result(file, launch)

    assert launch.calls == [(str(file), False)]
    assert message == f"Opened {file}"


def test_open_result__no_application_opens_file__shows_it_in_its_folder(tmp_path: Path) -> None:
    """Show the file in the file manager when opening it fails."""
    file = tmp_path / "a.md"
    file.write_text("alpha")
    launch = FakeLauncher(1)

    message = open_result(file, launch)

    assert launch.calls == [(str(file), False), (str(file), True)]
    assert str(file) in message


def test_open_result__file_deleted__opens_its_folder(tmp_path: Path) -> None:
    """Open the folder of a file that was deleted after indexing."""
    launch = FakeLauncher()

    message = open_result(tmp_path / "gone.md", launch)

    assert launch.calls == [(str(tmp_path), False)]
    assert message == f"The file no longer exists. Opened its folder: {tmp_path}"


def test_open_result__folder_deleted__opens_nothing(tmp_path: Path) -> None:
    """Only report the path when neither the file nor its folder exists."""
    launch = FakeLauncher()
    path = tmp_path / "gone" / "a.md"

    message = open_result(path, launch)

    assert launch.calls == []
    assert message == f"The file and its folder no longer exist: {path}"


def test_quiet_launcher__linux__runs_xdg_open_without_the_terminal(linux_popen: type[FakePopen]) -> None:
    """Keep the output of the opened application, such as Gtk warnings, out of the search results."""
    assert QuietLauncher()("/notes/a.md") == 0

    command, options = linux_popen.calls[0]
    assert command == ["xdg-open", "/notes/a.md"]
    assert options["stdin"] == options["stdout"] == options["stderr"] == subprocess.DEVNULL
    assert options["start_new_session"] is True


def test_quiet_launcher__no_wait__reaps_xdg_open_in_background(linux_popen: type[FakePopen]) -> None:
    """Wait for xdg-open in a background thread, so that it does not stay a zombie process."""
    QuietLauncher()("/notes/a.md")

    for thread in threading.enumerate():
        if thread is not threading.current_thread() and thread.daemon:
            thread.join(timeout=1)
    assert linux_popen.waits == 1


def test_quiet_launcher__locate__opens_the_folder(linux_popen: type[FakePopen]) -> None:
    """Open the folder of the file when asked to locate it."""
    QuietLauncher()("/notes/a.md", locate=True)

    assert linux_popen.calls[0][0] == ["xdg-open", str(Path("/notes"))]


def test_quiet_launcher__wait__returns_exit_code(linux_popen: type[FakePopen]) -> None:
    """Return the exit code of xdg-open when waiting for it."""
    assert QuietLauncher()("/notes/a.md", wait=True) == 3


def test_quiet_launcher__no_xdg_open__returns_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a failure, not a traceback, on a server without xdg-open."""
    monkeypatch.setattr(result_opener.sys, "platform", "linux")
    monkeypatch.setattr(result_opener.subprocess, "Popen", missing_xdg_open)

    assert QuietLauncher()("/notes/a.md") == 1


def test_quiet_launcher__macos__uses_click_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave macOS and Windows to click.launch, which does not write to the terminal there."""
    launch = FakeLauncher(0)
    monkeypatch.setattr(result_opener.sys, "platform", "darwin")
    monkeypatch.setattr(result_opener.click, "launch", launch)

    assert QuietLauncher()("/notes/a.md", locate=True) == 0
    assert launch.calls == [("/notes/a.md", True)]
