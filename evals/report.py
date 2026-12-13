"""Put the newest result of every run in one table: a row for each run, the metrics and settings on top.

Run it with `make report`. It reads evals/results/, prints the tables, and writes them to evals/RESULTS.md, and the
same rows to evals/results.csv.
"""

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

from evals.scoring import Summary

EVALS_DIRECTORY = Path(__file__).parent
"""The folder of the evals."""
RUNS_DIRECTORY = EVALS_DIRECTORY / "runs"
"""The folder that holds the run folders."""
RESULTS_DIRECTORY = EVALS_DIRECTORY / "results"
"""The folder that keeps the results of all runs."""
REPORT_FILE = EVALS_DIRECTORY / "RESULTS.md"
"""The file that keeps the last report as tables."""
CSV_REPORT_FILE = EVALS_DIRECTORY / "results.csv"
"""The file that keeps the last report as CSV, one line for each run, for a spreadsheet."""
CSV_SUMMARY_KEYS = ("tasks", "hit_at_1", "hit_at_3", "hit_at_5", "mrr", "not_found", "median_seconds")
"""The totals of a run that the CSV has a column for, in column order."""
CSV_GROUP_KEYS = ("hit_at_1", "mrr")
"""The totals of each group of tasks that the CSV has a column for, such as inference_hit_at_1."""
MISSING = "–"
"""The text of a cell whose value the result does not record."""
BYTES_PER_MEGABYTE = 1024 * 1024
"""The bytes of one MB in the DB size column."""
INTRODUCTION = (
    "The newest result of each run in `evals/results`, best MRR first, with the label of the result in bold, such as\n"
    "**baseline**. Written by `make report`; do not edit by hand.\n"
    "hit@k is the share of questions whose answer document is among the first k documents found. MRR is the mean\n"
    "of 1/rank. Chunk and Overlap are in tokens. Chunking is how files that are not Markdown are split, and Over\n"
    "budget counts the stored chunks with more tokens than Chunk. Search is the median time of one search. See\n"
    "evals/README.md."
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
    "Chunking",
    "Chunks",
    "Over budget",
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
        chunking: The chunking strategy of the files that are not Markdown. words for a result that does not record
            it, because the word splitter was the only one before.
        near_duplicates: Whether near-duplicate detection was on.
        binary_search: Whether the search took its candidates by the binary vectors and reranked them by the full
            vectors. Off for a result that does not record it, because the search before it had no binary stage.
        summary: The totals of all tasks: hit rates, MRR, not found and search times.
        groups: The totals of each group of tasks, such as inference.
        index_seconds: The time to index all documents.
        database_bytes: The size of the database, or None when the result does not record it.
        chunks: The number of stored chunks, or None when the result does not record it.
        over_budget_chunks: The stored chunks over the chunk size in tokens, or None when the result does not record
            it.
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
    chunking: str
    near_duplicates: bool
    binary_search: bool
    summary: Summary
    groups: dict[str, Summary] = field(default_factory=dict)
    index_seconds: float = 0.0
    database_bytes: int | None = None
    chunks: int | None = None
    over_budget_chunks: int | None = None
    commit: str | None = None
    uncommitted: bool = False


@dataclass(frozen=True)
class Report:
    """Hold the newest result of each run, and the runs that have none.

    Attributes:
        rows: A row for each run with a result, best MRR first within each dataset.
        not_run: The run folders that have no result yet.
    """

    rows: list[ReportRow]
    not_run: list[str]


def collect_rows(results_directory: Path = RESULTS_DIRECTORY, runs_directory: Path = RUNS_DIRECTORY) -> Report:
    """Read the newest result of each run from the results folder, and find the run folders that have none.

    Args:
        results_directory: The folder that keeps the results of all runs.
        runs_directory: The folder that holds the run folders.

    Returns:
        A row for each run with a result, best MRR first within each dataset, and the run folders without one.
    """
    newest: dict[str, ReportRow] = {}
    for path in sorted(results_directory.glob("*.json")):
        row = read_row(path)
        newest[row.run] = row

    rows = sorted(newest.values(), key=lambda row: (row.dataset, -row.summary.get("mrr", 0)))
    run_names = sorted(path.name for path in runs_directory.iterdir() if (path / "config.json").is_file())
    return Report(rows=rows, not_run=[name for name in run_names if name not in newest])


def build_markdown(report: Report) -> str:
    """Write the report as Markdown.

    Args:
        report: The rows and the runs without a result.

    Returns:
        A table of all runs, a table of each group of tasks, and the runs that have no result yet.
    """
    sections = ["# Eval results", INTRODUCTION, _main_table(report.rows), *_group_tables(report.rows)]
    if report.not_run:
        sections.append(f"Not run yet: {', '.join(f'`{name}`' for name in report.not_run)}.")

    return "\n\n".join(sections) + "\n"


def build_csv(report: Report) -> str:
    """Write the report as CSV: one line for each run, with plain numbers, for a spreadsheet.

    The columns are the settings, the totals of CSV_SUMMARY_KEYS, the costs, the commit, and hit@1 and MRR of each
    group of tasks, such as inference_mrr. A value that the result does not record is empty. The runs without a
    result have no line.

    Args:
        report: The rows and the runs without a result.

    Returns:
        The CSV text with a header line.
    """
    groups = list(dict.fromkeys(group for row in report.rows for group in row.groups))
    header = [
        *("run", "label", "dataset", "language", "model", "chunk_size", "overlap", "chunking", "near_duplicates"),
        "binary_search",
        *CSV_SUMMARY_KEYS,
        *("index_seconds", "database_bytes", "chunks", "over_budget_chunks", "commit", "uncommitted"),
        *(f"{group}_{key}" for group in groups for key in CSV_GROUP_KEYS),
    ]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(_csv_values(row, groups) for row in report.rows)
    return buffer.getvalue()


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
        chunking=config.get("chunking_strategy", "words"),
        near_duplicates=config.get("near_duplicate_detection", False),
        binary_search=config.get("binary_search", False),
        summary=result["summary"],
        groups=result.get("groups", {}),
        index_seconds=indexing["seconds"],
        database_bytes=indexing.get("database_bytes"),
        chunks=indexing.get("chunks"),
        over_budget_chunks=indexing.get("over_budget_chunks"),
        commit=(system.get("commit") or "")[:12] or None,
        uncommitted=bool(system.get("uncommitted_changes")),
    )


def main() -> None:
    """Print the report, and write it to evals/RESULTS.md and evals/results.csv."""
    report = collect_rows()
    markdown = build_markdown(report)
    REPORT_FILE.write_text(markdown, encoding="utf-8")
    CSV_REPORT_FILE.write_text(build_csv(report), encoding="utf-8")
    print(markdown, end="")
    print(f"Wrote {REPORT_FILE} and {CSV_REPORT_FILE}")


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
        row.chunking,
        _optional(row.chunks),
        _optional(row.over_budget_chunks),
        "on" if row.near_duplicates else "off",
        "on" if row.binary_search else "off",
        row.language or MISSING,
        f"{row.index_seconds:.0f} s",
        size,
        f"{summary['median_seconds'] * 1000:.1f} ms" if "median_seconds" in summary else MISSING,
        commit,
    ]


def _optional(value: int | None) -> str:
    """Write a count, or MISSING when the result does not record it."""
    return MISSING if value is None else str(value)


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


def _csv_values(row: ReportRow, groups: list[str]) -> list[object]:
    """Return the values of the CSV line of a run, in the order of the header of build_csv."""
    settings = [row.run, row.label, row.dataset, row.language, row.model, row.chunk_size, row.overlap, row.chunking]
    flags = [_csv_bool(row.near_duplicates), _csv_bool(row.binary_search)]
    totals = [row.summary.get(key) for key in CSV_SUMMARY_KEYS]
    costs: list[object] = [row.index_seconds, row.database_bytes, row.chunks, row.over_budget_chunks]
    costs += [row.commit, _csv_bool(row.uncommitted)]
    group_values = [row.groups.get(group, {}).get(key) for group in groups for key in CSV_GROUP_KEYS]
    return ["" if value is None else value for value in [*settings, *flags, *totals, *costs, *group_values]]


def _csv_bool(value: bool) -> str:
    """Write a setting that is on or off as true or false, as spreadsheets spell it."""
    return "true" if value else "false"


if __name__ == "__main__":
    main()
