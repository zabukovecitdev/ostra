import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

BRANCH_NAME = re.compile(r"(feature|fix|refactor|docs|test|chore)/[a-z][a-z0-9]*(-[a-z][a-z0-9]*){1,4}")
"""A branch name: a type, a slash, then 2 to 5 lowercase words joined by hyphens, none starting with a digit."""

CURSOR_BRANCH_NAME = re.compile(r"cursor/[a-z][a-z0-9]*(-[a-z0-9]+){1,5}")
"""A Cursor cloud-agent branch: cursor/, then 2 to 6 lowercase segments; the last may be a short id."""

UNCHECKED_BRANCHES = frozenset({"master", "main", "HEAD", ""})
"""The main branches and the names git gives a detached or unborn checkout, which the rule does not cover."""


def test_current_branch_name_follows_the_naming_rule() -> None:
    """Name the branch <type>/<what-it-does>, e.g. feature/pdf-indexing or fix/ollama-unavailable-message."""
    branch = _current_branch()
    if branch in UNCHECKED_BRANCHES:
        pytest.skip(f"Branch {branch!r} is not a work branch")

    assert _is_allowed_branch_name(branch), (
        f"Rename branch {branch!r} to <type>/<what-it-does>: type is feature, fix, refactor, docs, test or chore, "
        "then 2 to 5 lowercase words joined by hyphens, with no session ID, random suffix or date; "
        "Cursor cloud-agent branches may use cursor/<slug>-<id>"
    )


@pytest.mark.parametrize(
    "name",
    [
        "feature/pdf-indexing",
        "fix/ollama-unavailable-message",
        "feature/bge-m3-model",
        "docs/branch-naming",
        "cursor/verify-ostra-skill-c273",
        "cursor/accept-cursor-cloud-agent-branches-2cf6",
    ],
)
def test_branch_name__valid_name__matches(name: str) -> None:
    """Accept names in the documented form, including Cursor cloud-agent branches."""
    assert _is_allowed_branch_name(name)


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
        "cursor/only",
        "cursor/Verify-Ostra-Skill-C273",
        "cursor/verify_ostra_skill_c273",
        "Cursor/verify-ostra-skill-c273",
        "cursor/",
    ],
)
def test_branch_name__invalid_name__does_not_match(name: str) -> None:
    """Reject names without a known type, with the wrong word count, with a date, or with capitals."""
    assert not _is_allowed_branch_name(name)


def _is_allowed_branch_name(name: str) -> bool:
    """Tell whether a work branch follows the human naming rule or the Cursor cloud-agent form."""
    return BRANCH_NAME.fullmatch(name) is not None or CURSOR_BRANCH_NAME.fullmatch(name) is not None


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
