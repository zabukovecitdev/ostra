import platform
import subprocess
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REPOSITORY_DIRECTORY = Path(__file__).parent.parent
"""The folder of the git repository that holds the evals."""
RESULT_PATHS = ("src", "evals/*.py", "pyproject.toml", "uv.lock")
"""The files whose changes can change the results of a run. Run folders and datasets are recorded on their own."""
PACKAGES = ("fastembed", "ollama", "sqlite-vec", "tokenizers")
"""The libraries that embed, tokenize and store, whose upgrades can change the results."""
GIT_TIMEOUT_SECONDS = 10
"""How long a git command may take before the version counts as unknown."""


@dataclass(frozen=True)
class CodeVersion:
    """Describe the code, the Python and the libraries that ran an eval: the system block of a result.

    The field order is the key order of the result. The git fields are None when the code is not in a git
    repository or git is not installed.

    Attributes:
        ostra_version: The installed version of ostra, or None when it is not installed.
        commit: The full git commit hash.
        branch: The branch name, or "HEAD" when no branch is checked out.
        uncommitted_changes: Whether files of RESULT_PATHS differ from the commit, new files included.
        python: The Python version.
        platform: The operating system and machine.
        packages: The version of each library that affects the results, or None for one that is not installed.
    """

    ostra_version: str | None = None
    commit: str | None = None
    branch: str | None = None
    uncommitted_changes: bool | None = None
    python: str = ""
    platform: str = ""
    packages: dict[str, str | None] = field(default_factory=dict)


def code_version(repository: Path = REPOSITORY_DIRECTORY) -> CodeVersion:
    """Describe the code, the Python and the libraries that run the evals.

    Args:
        repository: The folder of the git repository.

    Returns:
        The ostra version, the commit, the branch, whether there are uncommitted changes, the Python version, the
        platform and the library versions.
    """
    commit = _git(repository, "rev-parse", "HEAD")
    changes = _git(repository, "status", "--porcelain", "--", *RESULT_PATHS) if commit else None
    return CodeVersion(
        ostra_version=_package_version("ostra"),
        commit=commit,
        branch=_git(repository, "rev-parse", "--abbrev-ref", "HEAD") if commit else None,
        uncommitted_changes=bool(changes) if changes is not None else None,
        python=platform.python_version(),
        platform=platform.platform(),
        packages={name: _package_version(name) for name in PACKAGES},
    )


def describe(version: CodeVersion) -> str:
    """Write the code version of a run as one line for the report.

    Args:
        version: The code version of the run.

    Returns:
        A line such as "Code: f57e2af1c3d4 on master" or "Code: f57e2af1c3d4 on master, with uncommitted changes".
    """
    if version.commit is None:
        return "Code: unknown commit (not a git repository or git not installed)"

    line = f"Code: {version.commit[:12]} on {version.branch}"
    if version.uncommitted_changes:
        line += ", with uncommitted changes"

    return line


def _git(repository: Path, *arguments: str) -> str | None:
    """Run a git command in the repository and return its output, or None when git fails or is not installed."""
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repository,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None

    if completed.returncode != 0:
        return None

    return completed.stdout.strip()


def _package_version(name: str) -> str | None:
    """Return the installed version of a package, or None when it is not installed."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None
