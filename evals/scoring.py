import statistics
from dataclasses import dataclass

HIT_RANKS = (1, 3, 5)
"""The ranks that the summary counts hits for, such as hit@1 and hit@3."""

Summary = dict[str, int | float]
"""The totals of a run or of a group of tasks, keyed by name, such as hit_at_1 or mrr."""


@dataclass(frozen=True)
class TaskResult:
    """Hold the outcome of one task.

    Attributes:
        id: The ID of the task.
        question: The question of the task.
        expected: The file or files that answer the question.
        seconds: The time of the search: embedding the question plus the vector search.
        first_result: The document of the nearest chunk, or None when the search found nothing.
        first_distance: The cosine distance of the nearest chunk.
        expected_rank: The position of the expected document among the found documents, from 1, or None when it was not
            found. With several expected documents, the position of the best-ranked of them.
        top_documents: The first five documents.
        group: The group of the task, such as sl-en, or None when the task has no group.
    """

    id: int | str
    question: str
    expected: str | list[str]
    seconds: float
    first_result: str | None
    first_distance: float | None
    expected_rank: int | None
    top_documents: list[str]
    group: str | None = None


def summarize(results: list[TaskResult]) -> Summary:
    """Compute the totals of a run.

    Args:
        results: The results of every task.

    Returns:
        The hit rate at each rank of HIT_RANKS, the mean reciprocal rank and the search times.
    """
    if not results:
        return {"tasks": 0}

    ranks = [result.expected_rank for result in results]
    seconds = [result.seconds for result in results]
    hits = {f"hit_at_{cutoff}": _hit_rate(ranks, cutoff) for cutoff in HIT_RANKS}
    return {
        "tasks": len(results),
        **hits,
        "mrr": round(statistics.fmean(_reciprocal_rank(rank) for rank in ranks), 4),
        "not_found": ranks.count(None),
        "mean_seconds": round(statistics.fmean(seconds), 4),
        "median_seconds": round(statistics.median(seconds), 4),
        "max_seconds": round(max(seconds), 4),
    }


def summarize_groups(results: list[TaskResult]) -> dict[str, Summary]:
    """Compute the totals of each group of tasks.

    Args:
        results: The results of every task.

    Returns:
        The summary of each group, in the order the groups first appear. Empty when no task has a group.
    """
    groups: dict[str, list[TaskResult]] = {}
    for result in results:
        if result.group is not None:
            groups.setdefault(result.group, []).append(result)

    return {name: summarize(members) for name, members in groups.items()}


def expected_rank(documents: list[str], expected: str | list[str]) -> int | None:
    """Find the position of the expected document among the found documents.

    Args:
        documents: The found documents, nearest first, each once.
        expected: The file that answers the question, or the files when the answer needs several.

    Returns:
        The position from 1 of the best-ranked expected document, or None when none of them was found.
    """
    wanted = {expected} if isinstance(expected, str) else set(expected)
    return next((position for position, name in enumerate(documents, 1) if name in wanted), None)


def _reciprocal_rank(rank: int | None) -> float:
    """Return 1 / rank, or 0 when the expected document was not found."""
    if rank is None:
        return 0.0

    return 1 / rank


def _hit_rate(ranks: list[int | None], cutoff: int) -> float:
    """Return the share of the tasks whose expected document ranks at the cutoff or better, rounded to 4 decimals."""
    return round(sum(1 for rank in ranks if rank is not None and rank <= cutoff) / len(ranks), 4)
