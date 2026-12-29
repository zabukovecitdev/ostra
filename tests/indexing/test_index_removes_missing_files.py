from pathlib import Path
from typing import Never

import pytest
from conftest import make_fake_model

from ostra import index_session
from ostra.cli import commands, main
from ostra.config.app_config import AppConfig


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Workspace:
    """Provide an empty workspace."""
    return Workspace(tmp_path, monkeypatch, capsys)


class Workspace:
    """Folders of notes and an ostra database, indexed and searched through the command line."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        self.root = tmp_path
        self.config = AppConfig(database_path=tmp_path / "ostra.db", directories=[])
        self._monkeypatch = monkeypatch
        self._capsys = capsys
        monkeypatch.setattr(main, "load_config", lambda: self.config)

    def index(self, *arguments: str) -> str:
        """Run ostra index with the arguments, or with --all when there are none, and return what it printed."""
        self._capsys.readouterr()
        main.main(["index", *(arguments or ("--all",))])
        return self._capsys.readouterr().out

    def search(self) -> str:
        """Run ostra search for the notes and return what it printed."""
        main.main(["search", "alpha", "--limit", "10", "--no-interactive"])
        return self._capsys.readouterr().out

    def write(self, relative: str) -> Path:
        """Write a note with a text of its own, and create its folder."""
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"alpha beta note about {relative}")
        return path

    def configure(self, *folders: str) -> None:
        """Set the configured folders."""
        self.config = self.config.model_copy(update={"directories": [self.root / folder for folder in folders]})

    def configure_files(self, *files: Path) -> None:
        """Set the configured single files."""
        self.config = self.config.model_copy(update={"files": list(files)})

    def stored_files(self) -> list[str]:
        """Return the paths of the files that have chunks in the index, relative to the workspace, with /."""
        with index_session.open_index(self.config) as session:
            return [
                Path(d.document_id).relative_to(self.root).as_posix() for d in session.collection.stored_documents()
            ]


@pytest.fixture(autouse=True)
def fake_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the embedding model that main creates with the fake model."""
    monkeypatch.setattr(index_session, "build_embedding_model", lambda config, model_id=None: make_fake_model())


def test_index__file_deleted__search_no_longer_returns_it(workspace: Workspace) -> None:
    """Remove the chunks of a deleted file, report it, and stop returning it in search."""
    workspace.configure("notes")
    workspace.write("notes/kept.txt")
    deleted = workspace.write("notes/deleted.txt")
    workspace.index()
    deleted.unlink()

    output = workspace.index()

    assert "Removed 1 file from the index (deleted, moved or no longer in the folders)." in output
    assert workspace.stored_files() == ["notes/kept.txt"]
    assert "deleted.txt" not in workspace.search()


def test_index__file_moved__keeps_only_the_new_path(workspace: Workspace) -> None:
    """Remove the old path of a moved file and store its new path."""
    workspace.configure("notes")
    old = workspace.write("notes/old.txt")
    workspace.index()
    old.rename(workspace.root / "notes" / "new.txt")

    output = workspace.index()

    assert workspace.stored_files() == ["notes/new.txt"]
    assert "Removed 1 file" in output


def test_index__folder_removed_from_settings__removes_its_files(workspace: Workspace) -> None:
    """Remove every file of a folder that is no longer configured, also when the folder still exists."""
    workspace.configure("notes", "archive")
    workspace.write("notes/a.txt")
    workspace.write("archive/b.txt")
    workspace.index()
    workspace.configure("notes")

    output = workspace.index()

    assert "Removed 1 file" in output
    assert workspace.stored_files() == ["notes/a.txt"]


def test_index__directory_option__leaves_other_folders_alone(workspace: Workspace) -> None:
    """Remove only the missing files of the given folder, and keep the files of the configured folders."""
    workspace.configure("notes")
    workspace.write("notes/a.txt")
    workspace.index()
    deleted = workspace.write("given/deleted.txt")
    workspace.write("given/kept.txt")
    workspace.index("--directory", str(workspace.root / "given"))
    deleted.unlink()

    workspace.index("--directory", str(workspace.root / "given"))

    assert workspace.stored_files() == ["given/kept.txt", "notes/a.txt"]


def test_index__configured_folder_missing__keeps_its_files(workspace: Workspace) -> None:
    """Keep the files of a configured folder that does not exist, such as a drive that is not connected."""
    workspace.configure("notes", "drive")
    workspace.write("notes/a.txt")
    drive_file = workspace.write("drive/b.txt")
    workspace.index()
    drive_file.unlink()
    drive_file.parent.rmdir()

    output = workspace.index()

    assert "Removed" not in output
    assert workspace.stored_files() == ["drive/b.txt", "notes/a.txt"]


def test_index__run_fails__removes_nothing(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove nothing when the run stops with an error, because the missing files are not known then."""
    workspace.configure("notes")
    workspace.write("notes/a.txt")
    workspace.index()

    def fail(**kwargs: object) -> Never:
        raise ConnectionError("Failed to connect to Ollama.")

    monkeypatch.setattr(commands, "run_indexing", fail)

    with pytest.raises(ConnectionError):
        workspace.index()
    assert workspace.stored_files() == ["notes/a.txt"]


def test_index__nothing_missing__prints_no_removal(workspace: Workspace) -> None:
    """Print nothing about removed files when no file is missing."""
    workspace.configure("notes")
    workspace.write("notes/a.txt")

    assert "Removed" not in workspace.index()


def test_index__single_file__leaves_its_neighbours_alone(workspace: Workspace) -> None:
    """Index only the given file: its neighbours are neither added nor removed."""
    workspace.configure("notes")
    workspace.write("notes/old.txt")
    workspace.index()
    given = workspace.write("notes/given.txt")
    workspace.write("notes/new.txt")

    output = workspace.index(str(given))

    assert "Removed" not in output
    assert workspace.stored_files() == ["notes/given.txt", "notes/old.txt"]


def test_index_all__configured_file_outside_the_folders__keeps_it(workspace: Workspace) -> None:
    """Keep and update a single file of the settings, and remove it once the settings no longer name it."""
    workspace.configure("notes")
    workspace.write("notes/a.txt")
    single = workspace.write("other/single.txt")
    workspace.configure_files(single)

    workspace.index()
    assert workspace.stored_files() == ["notes/a.txt", "other/single.txt"]

    workspace.configure_files()
    workspace.index()
    assert workspace.stored_files() == ["notes/a.txt"]


def test_index__folder_above_a_configured_file__keeps_the_file(workspace: Workspace) -> None:
    """Keep a single file in a subfolder when the folder above it is indexed without its subfolders."""
    single = workspace.write("notes/deep/single.txt")
    workspace.write("notes/deep/other.txt")
    workspace.configure_files(single)
    workspace.index()

    workspace.index(str(workspace.root / "notes"))

    assert workspace.stored_files() == ["notes/deep/single.txt"]


def test_index_all__configured_file_deleted__removes_it(workspace: Workspace) -> None:
    """Remove a single file that was deleted from its folder."""
    single = workspace.write("notes/single.txt")
    workspace.configure_files(single)
    workspace.index()
    single.unlink()

    assert "Removed 1 file" in workspace.index()
    assert workspace.stored_files() == []
