import pytest

from evals.scoring import TaskResult, expected_rank, summarize, summarize_groups


def result(rank: int | None, group: str | None = None) -> TaskResult:
    """Build the result of a task whose expected document ranked at the given rank."""
    return TaskResult(1, "q", "a.txt", 0.1, "a.txt", 0.2, rank, [], group)


def test_summarize_counts_hits_and_reciprocal_ranks() -> None:
    summary = summarize([result(1), result(2), result(None), result(4)])

    assert summary["hit_at_1"] == 0.25
    assert summary["hit_at_3"] == 0.5
    assert summary["hit_at_5"] == 0.75
    assert summary["mrr"] == pytest.approx((1 + 0.5 + 0 + 0.25) / 4, abs=1e-4)
    assert summary["not_found"] == 1


def test_summarize_without_results() -> None:
    assert summarize([]) == {"tasks": 0}


def test_summarize_groups_totals_each_group_and_skips_tasks_without_one() -> None:
    groups = summarize_groups([result(1, "sl-en"), result(None, "sl-en"), result(2, "en-sl"), result(1)])

    assert list(groups) == ["sl-en", "en-sl"]
    assert groups["sl-en"]["hit_at_1"] == 0.5
    assert groups["en-sl"]["mrr"] == 0.5


def test_summarize_groups_is_empty_when_no_task_has_a_group() -> None:
    assert summarize_groups([result(1)]) == {}


def test_expected_rank_of_one_expected_document() -> None:
    assert expected_rank(["a.txt", "b.txt"], "b.txt") == 2


def test_expected_rank_takes_the_best_ranked_of_several_expected_documents() -> None:
    assert expected_rank(["a.txt", "b.txt", "c.txt"], ["c.txt", "b.txt"]) == 2


def test_expected_rank_when_no_expected_document_was_found() -> None:
    assert expected_rank(["a.txt"], ["b.txt", "c.txt"]) is None
