import csv
import json
from pathlib import Path

import pytest

from evals.report import Report, build_csv, build_markdown, collect_rows, read_row


def write_result(results: Path, run: str, name: str, mrr: float, database_bytes: int | None = 2 * 1024 * 1024) -> Path:
    """Write a result file of a run on the dataset news, with two groups of tasks, to the results folder."""
    indexing: dict[str, object] = {"documents": 3, "seconds": 42.4, "near_duplicate_chunks": 0}
    if database_bytes is not None:
        indexing["database_bytes"] = database_bytes
    summary = {"tasks": 4, "hit_at_1": 0.5, "hit_at_3": 0.75, "hit_at_5": 1.0, "mrr": mrr, "not_found": 0}
    result = {
        "name": name,
        "run": run,
        "system": {"commit": "b7d489ac643be82a63e8f89feb0d82b6dfd5a7d3", "uncommitted_changes": False},
        "dataset": {"name": "news", "language": "en"},
        "config": {"embedding_model": "potion", "chunk_size_tokens": 128, "chunk_overlap_tokens": 50},
        "indexing": indexing,
        "summary": summary | {"median_seconds": 0.0021},
        "groups": {"inference": summary, "temporal": summary | {"hit_at_1": 0.25}},
    }
    path = results / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return path


@pytest.fixture
def report(tmp_path: Path) -> Report:
    """Collect the rows of a results folder with three runs, and a runs folder with one more run that has no result.

    chunk128 has two results, so only the newer one counts. chunk128-binary starts with the name of chunk128, so
    the runs must be told apart by the run field, not by the file name.
    """
    results = tmp_path / "results"
    write_result(results, "chunk128", "20261201T100000Z-chunk128-b7d489ac643b", mrr=0.5)
    write_result(results, "chunk128", "20261202T100000Z-chunk128-b7d489ac643b", mrr=0.6)
    write_result(results, "chunk128-binary", "20261203T100000Z-chunk128-binary-b7d489ac643b", mrr=0.4)
    write_result(results, "chunk256", "20261201T100000Z-chunk256-b7d489ac643b", mrr=0.7, database_bytes=None)
    for run in ("chunk128", "chunk128-binary", "chunk256", "bge-m3"):
        (tmp_path / "runs" / run).mkdir(parents=True)
        (tmp_path / "runs" / run / "config.json").write_text("{}")
    return collect_rows(results, tmp_path / "runs")


def test_collect_rows_keeps_the_newest_result_of_each_run_with_the_best_mrr_first(report: Report) -> None:
    assert [(row.run, row.summary["mrr"]) for row in report.rows] == [
        ("chunk256", 0.7),
        ("chunk128", 0.6),
        ("chunk128-binary", 0.4),
    ]


def test_collect_rows_lists_the_runs_without_a_result(report: Report) -> None:
    assert report.not_run == ["bge-m3"]


def test_build_markdown_has_a_row_for_each_run(report: Report) -> None:
    markdown = build_markdown(report)

    rows = [line for line in markdown.splitlines() if line.startswith("| `")]
    assert rows[0].startswith("| `chunk256` | 0.50 | 0.75 | 1.00 | 0.700 |")
    assert rows[1].startswith("| `chunk128` | 0.50 | 0.75 | 1.00 | 0.600 |")
    assert "| potion | 128 | 50 | words | – | – | off | off | en | 42 s | 2.0 MB | 2.1 ms | `b7d489ac643b` |" in rows[1]
    assert "| 42 s | – |" in rows[0]


def test_build_markdown_has_a_table_of_each_group(report: Report) -> None:
    markdown = build_markdown(report)

    assert "| Run | inference hit@1 / MRR | temporal hit@1 / MRR |" in markdown
    assert "| `chunk128` | 0.50 / 0.600 | 0.25 / 0.600 |" in markdown


def test_build_markdown_lists_the_runs_without_a_result(report: Report) -> None:
    assert "Not run yet: `bge-m3`." in build_markdown(report)


def test_read_row_marks_uncommitted_changes(tmp_path: Path) -> None:
    path = write_result(tmp_path, "draft", "20261201T100000Z-draft-b7d489ac643b-uncommitted", mrr=0.5)
    result = json.loads(path.read_text())
    result["system"]["uncommitted_changes"] = True
    path.write_text(json.dumps(result))

    assert read_row(path).uncommitted is True


def test_build_markdown_shows_the_label_of_a_result(tmp_path: Path) -> None:
    path = write_result(tmp_path / "results", "chunk512", "20261203T100000Z-chunk512-b7d489ac643b-baseline", mrr=0.1)
    result = json.loads(path.read_text())
    path.write_text(json.dumps(result | {"label": "baseline"}))
    (tmp_path / "runs").mkdir()

    markdown = build_markdown(collect_rows(tmp_path / "results", tmp_path / "runs"))

    assert "| `chunk512` **baseline** | 0.50 |" in markdown
    assert "| `chunk512` **baseline** | 0.50 / 0.100 |" in markdown


def test_build_csv_has_a_line_for_each_run_with_plain_numbers(report: Report) -> None:
    lines = list(csv.DictReader(build_csv(report).splitlines()))

    assert [line["run"] for line in lines] == ["chunk256", "chunk128", "chunk128-binary"]
    assert lines[1]["mrr"] == "0.6"
    assert lines[1]["database_bytes"] == str(2 * 1024 * 1024)
    assert lines[1]["binary_search"] == "false"
    assert lines[1]["commit"] == "b7d489ac643b"
    assert lines[1]["temporal_hit_at_1"] == "0.25"
    assert lines[0]["database_bytes"] == ""
    assert lines[0]["label"] == ""
    assert lines[1]["chunking"] == "words"
    assert lines[1]["chunks"] == ""


def test_read_row__result_with_chunking_and_chunk_counts__shows_them(tmp_path: Path) -> None:
    """Show the chunking strategy and the chunk counts that a newer result records."""
    path = write_result(tmp_path, "chunk128-recursive", "20261213T100000Z-chunk128-recursive-b7d489ac643b", mrr=0.5)
    result = json.loads(path.read_text())
    result["config"]["chunking_strategy"] = "recursive"
    result["indexing"] |= {"chunks": 120, "over_budget_chunks": 0}
    path.write_text(json.dumps(result))

    row = read_row(path)

    assert (row.chunking, row.chunks, row.over_budget_chunks) == ("recursive", 120, 0)
    line = next(csv.DictReader(build_csv(Report(rows=[row], not_run=[])).splitlines()))
    assert (line["chunking"], line["chunks"], line["over_budget_chunks"]) == ("recursive", "120", "0")
