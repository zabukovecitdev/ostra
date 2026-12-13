import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from pathlib import Path

import click

CLICK_PLATFORMS = ("darwin", "win32")
"""The platforms where click.launch opens files without writing to the terminal. Elsewhere it runs xdg-open."""


class Launcher(ABC):
    """Open a file or folder in its default application, as click.launch does."""

    @abstractmethod
    def __call__(self, url: str, wait: bool = False, locate: bool = False) -> int:
        """Open a file or folder and return the exit code of the opener."""


class QuietLauncher(Launcher):
    """Open files and folders with xdg-open on Linux, away from the terminal, and with click.launch elsewhere."""

    def __call__(self, url: str, wait: bool = False, locate: bool = False) -> int:
        """Open a file or folder in its default application, and keep that application away from the terminal.

        On Linux, click.launch starts xdg-open with the terminal as its output, so the opened application writes its
        warnings, such as Gtk-WARNING lines, into the search results while they are on screen and breaks their redraw.
        Here xdg-open runs in its own session, without the terminal as its input or output. A background thread waits
        for it, so that a finished xdg-open does not stay behind as a zombie process. macOS and Windows keep
        click.launch.

        Args:
            url: The file or folder to open.
            wait: Wait until xdg-open ends and return its exit code.
            locate: Open the folder of the file instead of the file.

        Returns:
            0 when xdg-open started, its exit code when waited for, and 1 when xdg-open is missing.
        """
        if sys.platform in CLICK_PLATFORMS:
            return click.launch(url, wait=wait, locate=locate)

        target = str(Path(url).parent) if locate else url
        try:
            process = subprocess.Popen(
                ["xdg-open", target],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            return 1

        if wait:
            return process.wait()

        threading.Thread(target=process.wait, daemon=True).start()
        return 0


QUIET_LAUNCHER = QuietLauncher()
"""The launcher that open_result uses unless a test passes another."""


def open_result(path: Path, launch: Launcher = QUIET_LAUNCHER) -> str:
    """Open a file of a search in its default application, or its folder when the file cannot be opened.

    The default launcher uses open on macOS, the Windows shell on Windows, and a detached xdg-open elsewhere.

    Args:
        path: The file to open.
        launch: The function that opens a file or folder. Tests pass a fake.

    Returns:
        A line that tells the user what was opened.
    """
    if path.is_file():
        return _open_file(path, launch)

    if path.parent.is_dir():
        launch(str(path.parent))
        return f"The file no longer exists. Opened its folder: {path.parent}"

    return f"The file and its folder no longer exist: {path}"


def _open_file(path: Path, launch: Launcher) -> str:
    """Open an existing file, and show it in its folder when no application opens it.

    The exit code of the folder view is not checked, because Windows Explorer returns 1 even when it works.
    """
    if launch(str(path)) == 0:
        return f"Opened {path}"

    launch(str(path), locate=True)
    return f"No application opened the file. Tried to show it in its folder: {path}"
