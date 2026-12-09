"""Put the newest result of every run folder in one table: a row for each run, the metrics and settings on top.

Run it with `make report`. It prints the table and writes it to evals/RESULTS.md.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from evals.scoring import Summary

EVALS_DIRECTORY = Path(__file__).parent
"""The folder of the evals."""
RUNS_DIRECTORY = EVALS_DIRECTORY / "runs"
"""The folder that holds the run folders."""
REPORT_FILE = EVALS_DIRECTORY / "RESULTS.md"
"""The file that keeps the last report."""
MISSING = "–"
"""The text of a cell whose value the result does not record."""
BYTES_PER_MEGABYTE = 1024 * 1024
"""The bytes of one MB in the DB size column."""
INTRODUCTION = (
    "The newest result of each run in `evals/runs`, best MRR first, with the label of the result in bold, such as\n"
    "**baseline**. Written by `make report`; do not edit by hand.\n"
    "hit@k is the share of questions whose answer document is among the first k documents found. MRR is the mean\n"
    "of 1/rank. Chunk and Overlap are in tokens. Search is the median time of one search. See evals/README.md."
)
"""The text under the title of the report."""
COLUMNS = (
    "Run",
    "hit@1",
    "hit@3",
    "hit@5",
    "MRR",
    "Not found",
    "Questions",
    "Model",
    "Chunk",
    "Overlap",
    "Near-dup",
    "Binary search",
    "Language",
    "Index time",
    "DB size",
    "Search",
    "Commit",
)
"""The columns of the main table: the metrics first, then the settings and the costs."""


@dataclass(frozen=True)
class ReportRow:
    """Hold what the report shows of the newest result of one run.

    Attributes:
        run: The name of the run folder.
        label: The label of the result, such as baseline, or None when it has none.
        dataset: The name of the dataset.
        language: The language of the dataset, or None when the result does not record it.
        model: The embedding model.
        chunk_size: The chunk size in tokens that the run used.
        overlap: The tokens that two neighbor chunks share.
        near_duplicates: Whether near-duplicate detection was on.
        binary_search: Whether the search took its candidates by the binary vectors and reranked them by the full
            vectors. Off for a result that does not record it, because the search before it had no binary stage.
        summary: The totals of all tasks: hit rates, MRR, not found and search times.
        groups: The totals of each group of tasks, such as inference.
        index_seconds: The time to index all documents.
        database_bytes: The size of the database, or None when the result does not record it.
        commit: The first 12 characters of the commit, or None when it is not known.
        uncommitted: Whether the code had uncommitted changes.
    """

    run: str
    label: str | None
    dataset: str
    language: str | None
    model: str
    chunk_size: int
    overlap: int
    near_duplicates: bool
    binary_search: bool
    summary: Summary
    groups: dict[str, Summary] = field(default_factory=dict)
    index_seconds: float = 0.0
    database_bytes: int | None = None
    commit: str | None = None
    uncommitted: bool = False


def build_report(runs_directory: Path = RUNS_DIRECTORY) -> str:
    """Write the report of the newest result of every run folder as Markdown.

    Args:
        runs_directory: The folder that holds the run folders.

    Returns:
        A table of all runs, best MRR first within each dataset, a table of each group of tasks, and the runs that
        have no result yet.
    """
    rows: list[ReportRow] = []
    not_run: list[str] = []
    for run_directory in sorted(path for path in runs_directory.iterdir() if path.is_dir()):
        newest = newest_result(run_directory)
        if newest is None:
            not_run.append(run_directory.name)
        else:
            rows.append(read_row(newest))

    rows.sort(key=lambda row: (row.dataset, -row.summary.get("mrr", 0)))
    sections = ["# Eval results", INTRODUCTION, _main_table(rows), *_group_tables(rows)]
    if not_run:
        sections.append(f"Not run yet: {', '.join(f'`{name}`' for name in not_run)}.")

    return "\n\n".join(sections) + "\n"


def newest_result(run_directory: Path) -> Path | None:
    """Find the newest result file of a run folder.

    Args:
        run_directory: The run folder.

    Returns:
        The result file whose name sorts last, which is the newest because the name starts with the start time,
        or None when the run has no result yet.
    """
    files = sorted((run_directory / "results").glob("*.json"))
    return files[-1] if files else None


def read_row(path: Path) -> ReportRow:
    """Read what the report shows from a result file.

    Args:
        path: The result file.

    Returns:
        The row of the run.
    """
    result = json.loads(path.read_text())
    system = result.get("system") or {}
    indexing = result["indexing"]
    config = result["config"]
    return ReportRow(
        run=result["run"],
        label=result.get("label"),
        dataset=result["dataset"]["name"],
        language=result["dataset"].get("language"),
        model=config["embedding_model"],
        chunk_size=config["chunk_size_tokens"],
        overlap=config["chunk_overlap_tokens"],
        near_duplicates=config.get("near_duplicate_detection", False),
        binary_search=config.get("binary_search", False),
        summary=result["summary"],
        groups=result.get("groups", {}),
        index_seconds=indexing["seconds"],
        database_bytes=indexing.get("database_bytes"),
        commit=(system.get("commit") or "")[:12] or None,
        uncommitted=bool(system.get("uncommitted_changes")),
    )


def main() -> None:
    """Print the report and write it to evals/RESULTS.md."""
    report = build_report()
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Wrote {REPORT_FILE}")


def _share(summary: Summary, key: str) -> str:
    """Write a hit rate of a summary with two decimals, or MISSING when the summary has none."""
    return _number(summary, key, 2)


def _number(summary: Summary, key: str, decimals: int) -> str:
    """Write a number of a summary with the given decimals, or MISSING when the summary has none."""
    if key not in summary:
        return MISSING

    return f"{summary[key]:.{decimals}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    """Write a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    return "\n".join(lines)


def _run_cell(row: ReportRow) -> str:
    """Write the run name, with the label of its result in bold, such as `potion-chunk128` **baseline**."""
    if not row.label:
        return f"`{row.run}`"

    return f"`{row.run}` **{row.label}**"


def _cells(row: ReportRow) -> list[str]:
    """Return the cells of a row of the main table, in the order of COLUMNS."""
    summary = row.summary
    size = MISSING if row.database_bytes is None else f"{row.database_bytes / BYTES_PER_MEGABYTE:.1f} MB"
    commit = MISSING if row.commit is None else f"`{row.commit}`" + (" (uncommitted)" if row.uncommitted else "")
    return [
        _run_cell(row),
        _share(summary, "hit_at_1"),
        _share(summary, "hit_at_3"),
        _share(summary, "hit_at_5"),
        _number(summary, "mrr", 3),
        str(summary.get("not_found", MISSING)),
        str(summary.get("tasks", MISSING)),
        row.model,
        str(row.chunk_size),
        str(row.overlap),
        "on" if row.near_duplicates else "off",
        "on" if row.binary_search else "off",
        row.language or MISSING,
        f"{row.index_seconds:.0f} s",
        size,
        f"{summary['median_seconds'] * 1000:.1f} ms" if "median_seconds" in summary else MISSING,
        commit,
    ]


def _main_table(rows: list[ReportRow]) -> str:
    """Write the table of all runs: one row for each run, the metrics and the settings as columns."""
    return _table(list(COLUMNS), [_cells(row) for row in rows])


def _group_tables(rows: list[ReportRow]) -> list[str]:
    """Write a table of hit@1 and MRR for each group of tasks, one for each dataset whose tasks have groups."""
    tables: list[str] = []
    for dataset in dict.fromkeys(row.dataset for row in rows):
        members = [row for row in rows if row.dataset == dataset]
        groups = list(dict.fromkeys(group for row in members for group in row.groups))
        if not groups:
            continue

        header = ["Run", *(f"{group} hit@1 / MRR" for group in groups)]
        cells = [[_run_cell(row), *(_group_cell(row, group) for group in groups)] for row in members]
        tables.append(f"## {dataset} by question type\n\n{_table(header, cells)}")

    return tables


def _group_cell(row: ReportRow, group: str) -> str:
    """Write the hit@1 and the MRR of one group of a run, such as 0.35 / 0.526."""
    summary = row.groups.get(group)
    if summary is None:
        return MISSING

    return f"{_share(summary, 'hit_at_1')} / {_number(summary, 'mrr', 3)}"


if __name__ == "__main__":
    main()
