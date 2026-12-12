import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

BRANCH_NAME = re.compile(r"(feature|fix|refactor|docs|test|chore)/[a-z][a-z0-9]*(-[a-z][a-z0-9]*){1,4}")
"""A branch name: a type, a slash, then 2 to 5 lowercase words joined by hyphens, none starting with a digit."""

UNCHECKED_BRANCHES = frozenset({"master", "main", "HEAD", ""})
"""The main branches and the names git gives a detached or unborn checkout, which the rule does not cover."""


def test_current_branch_name_follows_the_naming_rule() -> None:
    """Name the branch <type>/<what-it-does>, e.g. feature/pdf-indexing or fix/ollama-unavailable-message."""
    branch = _current_branch()
    if branch in UNCHECKED_BRANCHES:
        pytest.skip(f"Branch {branch!r} is not a work branch")

    assert BRANCH_NAME.fullmatch(branch), (
        f"Rename branch {branch!r} to <type>/<what-it-does>: type is feature, fix, refactor, docs, test or chore, "
        "then 2 to 5 lowercase words joined by hyphens, with no session ID, random suffix or date"
    )


@pytest.mark.parametrize(
    "name",
    ["feature/pdf-indexing", "fix/ollama-unavailable-message", "feature/bge-m3-model", "docs/branch-naming"],
)
def test_branch_name__valid_name__matches(name: str) -> None:
    """Accept names in the documented form."""
    assert BRANCH_NAME.fullmatch(name)


@pytest.mark.parametrize(
    "name",
    [
        "ccr-0db9512d-m368vu",
        "solid-refactor",
        "feature/indexing",
        "feature/add-the-new-pdf-indexing-step",
        "fix/ollama-2026-12-12",
        "feature/PDF-indexing",
        "bugfix/ollama-message",
    ],
)
def test_branch_name__invalid_name__does_not_match(name: str) -> None:
    """Reject names without a known type, with the wrong word count, with a date, or with capitals."""
    assert not BRANCH_NAME.fullmatch(name)


def _current_branch() -> str:
    """Return the branch under test: the pull request's source branch in GitHub Actions, otherwise git's branch."""
    pull_request_branch = os.environ.get("GITHUB_HEAD_REF")
    if pull_request_branch:
        return pull_request_branch
    if shutil.which("git") is None:
        return ""
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()
