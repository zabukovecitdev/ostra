import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import WordTokenizer, make_spec

from evals.code_version import CodeVersion
from evals.dataset import dataset_fingerprint
from evals.runner import RunOutput, parse_label, resolve_run_directory, result_name, run_evals
from ostra.models.app_config import AppConfig
from ostra.providers.embeddings.embedding_provider import EmbeddingProvider
from ostra.services.embedding.embedding_model import EmbeddingModel

KEYWORDS = ("bees", "rivers", "stars", "ships")
"""The words that the keyword embedding provider gives a dimension each."""
KEYWORD_SPEC = make_spec("keyword-model", len(KEYWORDS))
"""The embedding model of the keyword provider, with one dimension per keyword."""
FIXED_SYSTEM = CodeVersion(commit="abc123", branch="main", uncommitted_changes=False)
"""The code version recorded in a run, fixed so that the output is predictable."""
STARTED = datetime(2026, 11, 26, 23, 12, 45, tzinfo=UTC)
"""The start time of a run in the result name tests."""
COMMIT = "b7d489ac643be82a63e8f89feb0d82b6dfd5a7d3"
"""A full commit hash, which the result name shortens to 12 characters."""


@pytest.fixture
def datasets_directory(tmp_path: Path) -> Path:
    """Provide a datasets folder with one dataset of three documents and three tasks."""
    datasets = tmp_path / "datasets"
    data = datasets / "tiny" / "data"
    data.mkdir(parents=True)
    (data / "bees.txt").write_text("bees make honey and bees dance")
    (data / "rivers.txt").write_text("rivers flow to the sea and rivers carve valleys")
    (data / "stars.txt").write_text("stars shine at night")
    tasks = [
        {"id": 1, "question": "what do bees make", "expected": "bees.txt", "group": "easy"},
        {"id": 2, "question": "where do rivers flow", "expected": "rivers.txt", "group": "easy"},
        {"id": 3, "question": "what do bees dance about", "expected": "stars.txt", "group": "hard"},
    ]
    (datasets / "tiny" / "tasks.json").write_text(json.dumps(tasks))
    return datasets


@pytest.fixture
def run_directory(tmp_path: Path) -> Path:
    """Provide a run folder whose config names the tiny dataset."""
    run = tmp_path / "runs" / "r-test"
    run.mkdir(parents=True)
    config = {"dataset": "tiny", "chunk_size_tokens": 20, "chunk_overlap_tokens": 0, "search_limit": 1}
    (run / "config.json").write_text(json.dumps(config))
    return run


def run(
    run_directory: Path, datasets_directory: Path, system: CodeVersion = FIXED_SYSTEM, label: str | None = None
) -> RunOutput:
    """Run the evals of a run folder with the keyword model and a fixed code version, saving to a test folder."""
    return run_evals(
        run_directory,
        label=label,
        build_model=build_keyword_model,
        datasets_directory=datasets_directory,
        read_code_version=lambda: system,
        results_directory=results_folder(run_directory),
    )


def results_folder(run_directory: Path) -> Path:
    """Return the results folder of the tests: next to the runs folder of the run, as in evals/."""
    return run_directory.parent.parent / "results"


def build_keyword_model(config: AppConfig) -> EmbeddingModel:
    """Stand in for the real model."""
    return EmbeddingModel(spec=KEYWORD_SPEC, provider=KeywordEmbeddingProvider(KEYWORD_SPEC), tokenizer=WordTokenizer())


class KeywordEmbeddingProvider(EmbeddingProvider):
    """Embed a text as the counts of a few keywords, so that a question finds the file that names its keyword."""

    def _embed(self, text: str) -> list[float]:
        """Return the count of each keyword, plus a small constant so that no vector is zero."""
        words = text.lower().split()
        return [words.count(keyword) + 0.01 for keyword in KEYWORDS]


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the Ollama check, because the keyword model stands in for an Ollama model."""
    monkeypatch.setattr("evals.runner.require_ollama_model", lambda config: None)


def test_run_evals_writes_the_rank_of_each_expected_document(run_directory: Path, datasets_directory: Path) -> None:
    output = run(run_directory, datasets_directory)

    written = json.loads((results_folder(run_directory) / f"{output.name}.json").read_text())
    assert written == json.loads(output.to_json())
    assert [task.first_result for task in output.tasks] == ["bees.txt", "rivers.txt", "bees.txt"]
    assert [task.expected_rank for task in output.tasks] == [1, 1, None]
    assert all(task.seconds >= 0 for task in output.tasks)
    assert output.run == "r-test"
    assert output.system == FIXED_SYSTEM
    assert output.dataset == {
        "name": "tiny",
        "language": None,
        "fingerprint": dataset_fingerprint(datasets_directory / "tiny"),
        "documents": 3,
        "tasks": 3,
    }
    assert output.config["search_limit"] == 1
    assert output.indexing.documents == 3
    (model_database,) = run_directory.glob("ostra-*.db")
    assert output.indexing.database_bytes == model_database.stat().st_size > 0
    assert output.config["chunking_strategy"] == "words"
    assert output.indexing.chunks >= 3
    assert output.indexing.over_budget_chunks == 0
    assert 0 < output.indexing.mean_chunk_tokens <= output.indexing.max_chunk_tokens
    assert output.summary["hit_at_1"] == pytest.approx(2 / 3, abs=1e-4)
    assert output.summary["not_found"] == 1
    assert output.groups["easy"]["hit_at_1"] == 1.0
    assert output.groups["hard"]["not_found"] == 1
    assert [task.group for task in output.tasks] == ["easy", "easy", "hard"]
    assert len(list(run_directory.glob("ostra-*.db"))) == 1
    assert list((datasets_directory / "tiny").glob("*.db")) == []


def test_run_evals_prints_each_step(
    run_directory: Path, datasets_directory: Path, capsys: pytest.CaptureFixture
) -> None:
    run(run_directory, datasets_directory)

    printed = capsys.readouterr().out
    assert [line[:5] for line in printed.splitlines() if line.startswith("[")] == [f"[{n}/7]" for n in range(1, 8)]
    assert "MISS rank= -" in printed
    assert "hard: tasks=1" in printed


def test_run_evals_names_the_result_after_the_run_the_commit_and_the_label(
    run_directory: Path, datasets_directory: Path
) -> None:
    output = run(run_directory, datasets_directory, CodeVersion(commit=COMMIT, uncommitted_changes=False), "rerank")

    assert output.name.endswith("-r-test-b7d489ac643b-rerank")
    assert output.label == "rerank"
    assert (results_folder(run_directory) / f"{output.name}.json").is_file()


def test_run_evals_keeps_each_result_in_its_own_file(run_directory: Path, datasets_directory: Path) -> None:
    first = run(run_directory, datasets_directory, CodeVersion(commit="a" * 40, uncommitted_changes=False))
    second = run(run_directory, datasets_directory, CodeVersion(commit="b" * 40, uncommitted_changes=False))

    kept = {path.stem: json.loads(path.read_text()) for path in (results_folder(run_directory)).iterdir()}
    assert kept == {first.name: json.loads(first.to_json()), second.name: json.loads(second.to_json())}


def test_run_evals_starts_from_an_empty_database_each_time(run_directory: Path, datasets_directory: Path) -> None:
    run(run_directory, datasets_directory)
    for database in run_directory.glob("ostra-*.db"):
        database.write_text("not a database")

    run(run_directory, datasets_directory)
    (datasets_directory / "tiny" / "data" / "stars.txt").unlink()

    output = run(run_directory, datasets_directory)

    assert "stars.txt" not in {name for task in output.tasks for name in task.top_documents}


def test_run_evals_keeps_the_database_in_the_run_folder(
    run_directory: Path, datasets_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSTRA_DATABASE_PATH", str(run_directory / "elsewhere.db"))

    run(run_directory, datasets_directory)

    assert len(list(run_directory.glob("ostra-*.db"))) == 1
    assert list(run_directory.glob("elsewhere*.db")) == []


def test_run_evals_uses_the_default_search_limit(run_directory: Path, datasets_directory: Path) -> None:
    (run_directory / "config.json").write_text(
        json.dumps({"dataset": "tiny", "chunk_size_tokens": 20, "chunk_overlap_tokens": 0})
    )

    assert run(run_directory, datasets_directory).config["search_limit"] == 50


def test_run_evals_requires_a_dataset(run_directory: Path, datasets_directory: Path) -> None:
    (run_directory / "config.json").write_text("{}")

    with pytest.raises(ValueError, match="must name a dataset"):
        run(run_directory, datasets_directory)


def test_run_evals_rejects_an_unknown_dataset(run_directory: Path, datasets_directory: Path) -> None:
    (run_directory / "config.json").write_text(json.dumps({"dataset": "missing"}))

    with pytest.raises(ValueError, match="Dataset with a tasks.json not found"):
        run(run_directory, datasets_directory)


@pytest.mark.parametrize(("detection", "skipped"), [(True, 1), (False, 0)])
def test_run_evals_records_the_near_duplicate_detection_and_the_skipped_chunks(
    run_directory: Path, datasets_directory: Path, detection: bool, skipped: int
) -> None:
    """Skip a copy of a document when the detection is on, and record the setting and the count."""
    data = datasets_directory / "tiny" / "data"
    (data / "bees-copy.txt").write_text((data / "bees.txt").read_text())
    config = json.loads((run_directory / "config.json").read_text())
    (run_directory / "config.json").write_text(json.dumps(config | {"near_duplicate_detection": detection}))

    output = run(run_directory, datasets_directory)

    assert output.config["near_duplicate_detection"] is detection
    assert output.indexing.near_duplicate_chunks == skipped


def test_resolve_run_directory_rejects_a_folder_without_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_run_directory(str(tmp_path))


def test_resolve_run_directory_finds_the_baseline_run() -> None:
    assert resolve_run_directory("potion-chunk128").name == "potion-chunk128"


def test_result_name_has_the_start_time_the_run_and_the_commit() -> None:
    system = CodeVersion(commit=COMMIT, uncommitted_changes=False)

    assert result_name(STARTED, "v1-baseline", system) == "20261126T231245Z-v1-baseline-b7d489ac643b"


def test_result_name_marks_uncommitted_changes_and_ends_with_the_label() -> None:
    system = CodeVersion(commit=COMMIT, uncommitted_changes=True)

    name = result_name(STARTED, "v1-baseline", system, "new-chunker")

    assert name == "20261126T231245Z-v1-baseline-b7d489ac643b-uncommitted-new-chunker"


def test_result_name_without_a_commit() -> None:
    assert result_name(STARTED, "v1-baseline", CodeVersion()) == "20261126T231245Z-v1-baseline-unknown"


@pytest.mark.parametrize("label", ["rerank", "new-chunker", "bm25-v2"])
def test_parse_label_accepts_lowercase_words_joined_by_hyphens(label: str) -> None:
    assert parse_label(label) == label


@pytest.mark.parametrize("label", ["", "New", "two words", "../up", "trailing-", "a--b"])
def test_parse_label_rejects_other_text(label: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_label(label)
