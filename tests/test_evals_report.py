import json
from pathlib import Path

import pytest

from evals.report import build_report, newest_result, read_row


def write_result(runs: Path, run: str, name: str, mrr: float, database_bytes: int | None = 2 * 1024 * 1024) -> Path:
    """Write a result file of a run on the dataset news, with two groups of tasks."""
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
    path = runs / run / "results" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return path


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """Provide a runs folder with two runs that have results and one that has none."""
    write_result(tmp_path, "chunk128", "20261201T100000Z-chunk128-b7d489ac643b", mrr=0.5)
    write_result(tmp_path, "chunk128", "20261202T100000Z-chunk128-b7d489ac643b", mrr=0.6)
    write_result(tmp_path, "chunk256", "20261201T100000Z-chunk256-b7d489ac643b", mrr=0.7, database_bytes=None)
    (tmp_path / "bge-m3").mkdir()
    return tmp_path


def test_build_report_has_a_row_for_each_run_with_the_best_mrr_first(runs: Path) -> None:
    report = build_report(runs)

    rows = [line for line in report.splitlines() if line.startswith("| `")]
    assert rows[0].startswith("| `chunk256` | 0.50 | 0.75 | 1.00 | 0.700 |")
    assert rows[1].startswith("| `chunk128` | 0.50 | 0.75 | 1.00 | 0.600 |")
    assert "| potion | 128 | 50 | off | off | en | 42 s | 2.0 MB | 2.1 ms | `b7d489ac643b` |" in rows[1]
    assert "| 42 s | – |" in rows[0]


def test_build_report_has_a_table_of_each_group(runs: Path) -> None:
    report = build_report(runs)

    assert "| Run | inference hit@1 / MRR | temporal hit@1 / MRR |" in report
    assert "| `chunk128` | 0.50 / 0.600 | 0.25 / 0.600 |" in report


def test_build_report_lists_the_runs_without_a_result(runs: Path) -> None:
    assert "Not run yet: `bge-m3`." in build_report(runs)


def test_newest_result_is_the_last_by_name(runs: Path) -> None:
    newest = newest_result(runs / "chunk128")

    assert newest is not None
    assert newest.name.startswith("20261202T")
    assert newest_result(runs / "bge-m3") is None


def test_read_row_marks_uncommitted_changes(tmp_path: Path) -> None:
    path = write_result(tmp_path, "draft", "20261201T100000Z-draft-b7d489ac643b-uncommitted", mrr=0.5)
    result = json.loads(path.read_text())
    result["system"]["uncommitted_changes"] = True
    path.write_text(json.dumps(result))

    assert read_row(path).uncommitted is True


def test_build_report_shows_the_label_of_a_result(runs: Path) -> None:
    path = write_result(runs, "chunk512", "20261203T100000Z-chunk512-b7d489ac643b-baseline", mrr=0.1)
    result = json.loads(path.read_text())
    path.write_text(json.dumps(result | {"label": "baseline"}))

    report = build_report(runs)

    assert "| `chunk512` **baseline** | 0.50 |" in report
    assert "| `chunk512` **baseline** | 0.50 / 0.100 |" in report
