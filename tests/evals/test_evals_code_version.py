import shutil
import subprocess
from pathlib import Path

import pytest

from evals.code_version import CodeVersion, code_version, describe

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Provide a git repository on branch main with one commit of a source file and a run config."""
    git(tmp_path, "init", "--quiet", "--initial-branch=main")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "search.py").write_text("LIMIT = 5\n")
    (tmp_path / "evals" / "runs" / "r1").mkdir(parents=True)
    (tmp_path / "evals" / "runs" / "r1" / "config.json").write_text("{}\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "-m", "first")
    return tmp_path


def git(repository: Path, *arguments: str) -> str:
    """Run a git command in the repository with a fixed author and return its output."""
    command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *arguments]
    return subprocess.run(command, cwd=repository, capture_output=True, text=True, check=True).stdout.strip()


@needs_git
def test_code_version_of_a_clean_checkout(repository: Path) -> None:
    system = code_version(repository)

    assert (system.commit, system.branch, system.uncommitted_changes) == (
        git(repository, "rev-parse", "HEAD"),
        "main",
        False,
    )


@needs_git
def test_code_version_reports_a_changed_source_file(repository: Path) -> None:
    (repository / "src" / "search.py").write_text("LIMIT = 10\n")

    assert code_version(repository).uncommitted_changes is True


@needs_git
def test_code_version_reports_a_new_source_file(repository: Path) -> None:
    (repository / "src" / "rerank.py").write_text("WEIGHT = 1\n")

    assert code_version(repository).uncommitted_changes is True


@needs_git
def test_code_version_ignores_changes_to_run_folders(repository: Path) -> None:
    (repository / "evals" / "runs" / "r1" / "config.json").write_text('{"search_limit": 10}\n')
    (repository / "evals" / "runs" / "r1" / "results").mkdir()
    (repository / "evals" / "runs" / "r1" / "results" / "result.json").write_text("{}\n")

    assert code_version(repository).uncommitted_changes is False


@needs_git
def test_code_version_names_a_detached_checkout_head(repository: Path) -> None:
    git(repository, "checkout", "--quiet", "--detach")

    assert code_version(repository).branch == "HEAD"


@needs_git
def test_code_version_outside_a_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    system = code_version(tmp_path)

    assert (system.commit, system.branch, system.uncommitted_changes) == (None, None, None)


def test_code_version_without_git(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")

    assert code_version(repository).commit is None


def test_code_version_lists_the_versions_of_ostra_python_and_the_libraries(tmp_path: Path) -> None:
    system = code_version(tmp_path)

    assert system.ostra_version
    assert system.python
    assert system.packages["sqlite-vec"]


def test_describe_a_clean_checkout() -> None:
    system = CodeVersion(commit="f57e2af1c3d4e5f6", branch="main", uncommitted_changes=False)

    assert describe(system) == "Code: f57e2af1c3d4 on main"


def test_describe_uncommitted_changes() -> None:
    system = CodeVersion(commit="f57e2af1c3d4e5f6", branch="main", uncommitted_changes=True)

    assert describe(system) == "Code: f57e2af1c3d4 on main, with uncommitted changes"


def test_describe_without_git() -> None:
    assert describe(CodeVersion()).startswith("Code: unknown commit")
