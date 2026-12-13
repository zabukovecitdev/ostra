"""Run the retrieval evals of one run folder against its dataset.

A dataset holds the documents and the questions. It stays the same once runs use it, so that their results compare:

    evals/datasets/<dataset>/tasks.json   the questions and the file that answers each one
    evals/datasets/<dataset>/data/        the documents to index

A run holds the settings of one experiment and its results:

    evals/runs/<run>/config.json          the dataset name and the settings (model, chunk size, search limit)
    evals/runs/<run>/ostra-<model>.db     the database of the last run, rebuilt by every run
    evals/results/                        one file for each run of any run folder, named after its time, run,
                                          commit and label

Run it with `make evals <run>`, for example `make evals v1-baseline`, or `make evals v1-baseline LABEL=new-chunker`.
"""

import argparse
import json
import re
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from ollama import ResponseError

from evals.code_version import CodeVersion, code_version, describe
from evals.dataset import DATA_DIRECTORY, TASKS_FILE, Task, dataset_fingerprint, load_language, load_tasks
from evals.download import ensure_dataset
from evals.scoring import Summary, TaskResult, expected_rank, summarize, summarize_groups
from ostra.models.app_config import AppConfig
from ostra.models.near_duplicate_chunk import NearDuplicateChunk
from ostra.repositories.model_index import ModelIndex
from ostra.repositories.sqlite.sqlite_chunk_store import SqliteChunkStore
from ostra.services.chunk_search_service import ChunkSearchService
from ostra.services.embedding.embedding_model import EmbeddingModel
from ostra.services.embedding.embedding_model_factory import build_embedding_model
from ostra.services.ingestion.indexing_service import build_detector, run_indexing
from ostra.services.ingestion.source_factory import build_sources
from ostra.services.setup.ollama_check import require_ollama_model

EVALS_DIRECTORY = Path(__file__).parent
"""The folder of the evals."""
DATASETS_DIRECTORY = EVALS_DIRECTORY / "datasets"
"""The folder that holds the datasets."""
RUNS_DIRECTORY = EVALS_DIRECTORY / "runs"
"""The folder that holds the run folders."""
CONFIG_FILE = "config.json"
"""The file of a run folder that holds its dataset name and settings."""
DATABASE_FILE = "ostra.db"
"""The database path of a run folder. The run rebuilds the database of its model next to it, such as
ostra-potion-multilingual-128m.db."""
RESULTS_DIRECTORY = EVALS_DIRECTORY / "results"
"""The one folder that keeps the results of all runs, each in its own file named after the time, run and commit."""
RESULT_COMMIT_LENGTH = 12
"""The length of the commit hash in the name of a result file."""
DEFAULT_SEARCH_LIMIT = 50
"""The number of chunks each search returns. The expected document must be among them to get a rank."""
TOP_DOCUMENTS = 5
"""The number of found documents that the result of each task lists."""
STEPS = 7
"""The number of steps of a run, for the progress lines such as [3/7]."""
LABEL_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
"""The form of a label: lowercase words joined by hyphens, so that it fits in a file name."""

ModelBuilder = Callable[[AppConfig], EmbeddingModel]
"""Builds the embedding model from the settings. Tests pass one that builds a fake model."""
CodeVersionReader = Callable[[], CodeVersion]
"""Describes the code that runs. Tests pass one that returns a fixed version."""


@dataclass(frozen=True)
class RunSettings:
    """Hold the settings of one run, read from its config.json.

    Attributes:
        app_config: The ostra settings, with the database in the run folder and the documents of the dataset.
        search_limit: The number of chunks each search returns.
        dataset_name: The folder name of the dataset in evals/datasets.
        dataset_directory: The dataset folder.
    """

    app_config: AppConfig
    search_limit: int
    dataset_name: str
    dataset_directory: Path


@dataclass(frozen=True)
class Indexing:
    """Hold the outcome of the indexing of a run: the indexing block of a result.

    Attributes:
        documents: The number of indexed documents.
        seconds: The time to embed and store all documents, including the load of the near-duplicate detector.
        near_duplicate_chunks: The chunks skipped as near-duplicates. 0 when the detection is off.
        database_bytes: The size of the database file once the run closed it.
        chunks: The number of stored chunks.
        over_budget_chunks: The stored chunks with more model tokens than the chunk size.
        max_chunk_tokens: The model tokens of the longest stored chunk.
        mean_chunk_tokens: The mean model tokens of a stored chunk.
    """

    documents: int
    seconds: float
    near_duplicate_chunks: int
    database_bytes: int = 0
    chunks: int = 0
    over_budget_chunks: int = 0
    max_chunk_tokens: int = 0
    mean_chunk_tokens: float = 0.0


@dataclass(frozen=True)
class RunOutput:
    """Hold the result of one run, as its file in results/ stores it. The field order is the key order of the file.

    Attributes:
        name: The name of the result file without .json, which tells the result apart from every other one.
        label: What this run tries, given on the command line, or None.
        run: The name of the run folder.
        started_at: When the run started, in UTC, in ISO 8601.
        system: The version of the code and of the libraries.
        dataset: The dataset name, its language, its fingerprint and its number of documents and tasks.
        config: The settings that the run actually used.
        indexing: The indexing time, the skipped near-duplicate chunks and the size of the database.
        summary: The totals of all tasks.
        groups: The totals of each group of tasks. Empty when no task has a group.
        tasks: The result of each task.
    """

    name: str
    label: str | None
    run: str
    started_at: str
    system: CodeVersion
    dataset: dict[str, str | int | None]
    config: dict[str, str | int | bool]
    indexing: Indexing
    summary: Summary
    groups: dict[str, Summary]
    tasks: list[TaskResult]

    def to_json(self) -> str:
        """Return the result as indented JSON text, ending with a newline."""
        return json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n"


def run_evals(
    run_directory: Path,
    label: str | None = None,
    build_model: ModelBuilder = build_embedding_model,
    datasets_directory: Path = DATASETS_DIRECTORY,
    read_code_version: CodeVersionReader = code_version,
    results_directory: Path = RESULTS_DIRECTORY,
) -> RunOutput:
    """Run one eval. Each step prints one line, so the output shows how far the run got.

    1. Read config.json of the run folder and find its dataset.
    2. Read the questions of the dataset.
    3. Load the embedding model. For an Ollama model, check first that the server has it.
    4. Create an empty database in the run folder, replacing the one of the last run.
    5. Index the documents of the dataset into it.
    6. Search for each question and find the rank of the document that answers it.
    7. Score the run and save the result in a new file in evals/results/.

    Args:
        run_directory: The run folder.
        label: What this run tries, such as new-chunker. It goes in the name of the result file.
        build_model: Builds the embedding model from the settings.
        datasets_directory: The folder that holds the datasets.
        read_code_version: Describes the code that runs.
        results_directory: The folder that keeps the results of all runs.

    Returns:
        The result of the run, as written to its file in the results folder.
    """
    started = datetime.now(UTC).replace(microsecond=0)
    system = read_code_version()
    settings = _read_config(run_directory, datasets_directory)
    tasks = _read_tasks(settings)
    model = _load_model(settings, build_model)
    with _empty_database(run_directory, model.spec.model_id) as store:
        model_index = store.model_index(model.spec, create=True)
        indexing = _index_documents(settings, model_index, model)
        search = ChunkSearchService(
            embedding_provider=model.provider,
            model_index=model_index,
            binary_search=settings.app_config.binary_search,
        )
        results = _ask_questions(search, tasks, settings.search_limit)

    database_path = store.database_path(model.spec.model_id)
    chunk_size = model.chunk_size_tokens(settings.app_config.chunk_size_tokens)
    indexing = replace(indexing, database_bytes=_database_bytes(database_path))
    indexing = _measure_chunks(indexing, database_path, model, chunk_size)
    name = result_name(started, run_directory.name, system, label)
    output = RunOutput(
        name=name,
        label=label,
        run=run_directory.name,
        started_at=started.isoformat(),
        system=system,
        dataset=_describe_dataset(settings, indexing.documents, len(tasks)),
        config=_describe_config(settings, model),
        indexing=indexing,
        summary=summarize(results),
        groups=summarize_groups(results),
        tasks=results,
    )
    _save(results_directory, output)
    return output


def resolve_run_directory(name: str) -> Path:
    """Find the run folder from the name on the command line.

    Args:
        name: A folder name inside evals/runs, such as potion-chunk128, or a path to a run folder.

    Returns:
        The run folder.

    Raises:
        FileNotFoundError: When neither the path nor the folder inside evals/runs has a config.json.
    """
    for candidate in (Path(name), RUNS_DIRECTORY / name):
        if (candidate / CONFIG_FILE).is_file():
            return candidate.resolve()

    raise FileNotFoundError(f"Run folder with a {CONFIG_FILE} not found. Name={name}")


def result_name(started: datetime, run: str, version: CodeVersion, label: str | None = None) -> str:
    """Name the result of one run: the start time, the run, the commit, a mark for uncommitted changes and the label.

    The start time comes first, so that the files of a folder sort from the oldest to the newest.

    Args:
        started: When the run started, in UTC.
        run: The name of the run folder.
        version: The code version of the run.
        label: What the run tries, or None.

    Returns:
        A name such as 20261126T231245Z-v1-baseline-b7d489ac643b-new-chunker, with -uncommitted after the commit
        when files that affect the results had uncommitted changes, and unknown in place of the commit when it is
        not known.
    """
    commit = version.commit[:RESULT_COMMIT_LENGTH] if version.commit else "unknown"
    parts = [started.strftime("%Y%m%dT%H%M%SZ"), run, commit]
    if version.uncommitted_changes:
        parts.append("uncommitted")
    if label:
        parts.append(label)

    return "-".join(parts)


def parse_label(text: str) -> str:
    """Check a label from the command line.

    Args:
        text: The label, such as new-chunker.

    Returns:
        The label.

    Raises:
        argparse.ArgumentTypeError: When the label is not lowercase words joined by hyphens.
    """
    if not LABEL_PATTERN.fullmatch(text):
        raise argparse.ArgumentTypeError(
            f"Use lowercase letters, digits and hyphens, such as new-chunker. Label={text}"
        )

    return text


def main(argv: list[str] | None = None) -> None:
    """Run the evals of the run folder named on the command line.

    Args:
        argv: Command line arguments without the program name. Read sys.argv when None.
    """
    parser = argparse.ArgumentParser(prog="evals", description="Run the retrieval evals of one run folder.")
    parser.add_argument("run", help="Run folder inside evals/runs, such as v1-baseline, or a path to one.")
    parser.add_argument("--label", type=parse_label, help="What this run tries, such as new-chunker.")
    arguments = parser.parse_args(argv)
    try:
        run_evals(resolve_run_directory(arguments.run), label=arguments.label)
    except (OSError, ValueError, ResponseError) as error:
        sys.exit(str(error))


def _step(number: int, text: str) -> None:
    """Print the progress line of one step, such as [3/7] Loaded model bge-m3."""
    print(f"[{number}/{STEPS}] {text}", flush=True)


def _scores(summary: Summary) -> str:
    """Write the main scores of a summary in one line, such as tasks=30 hit@1=0.73 hit@3=0.97 mrr=0.844."""
    if not summary["tasks"]:
        return "tasks=0"

    return (
        f"tasks={summary['tasks']} hit@1={summary['hit_at_1']:.2f} hit@3={summary['hit_at_3']:.2f} "
        f"mrr={summary['mrr']:.3f} not_found={summary['not_found']}"
    )


def _read_config(run_directory: Path, datasets_directory: Path) -> RunSettings:
    """Step 1: read config.json of the run folder and find its dataset. Download the dataset when it is missing.

    The database always lives in the run folder and the documents always come from the dataset, so a run never
    touches the database of the config file in the home folder, even when OSTRA_ environment variables are set.

    Args:
        run_directory: The run folder.
        datasets_directory: The folder that holds the datasets.

    Returns:
        The settings of the run.

    Raises:
        ValueError: When the config file names no dataset, or the dataset has no tasks.json and cannot be
            downloaded.
    """
    values = json.loads((run_directory / CONFIG_FILE).read_text())
    dataset_name = values.pop("dataset", None)
    if not dataset_name:
        raise ValueError(f"{CONFIG_FILE} must name a dataset of {datasets_directory}. Run={run_directory}")

    dataset_directory = datasets_directory / dataset_name
    ensure_dataset(dataset_directory)
    if not (dataset_directory / TASKS_FILE).is_file():
        raise ValueError(f"Dataset with a {TASKS_FILE} not found. Dataset={dataset_directory}")

    search_limit = int(values.pop("search_limit", DEFAULT_SEARCH_LIMIT))
    app_config = AppConfig(**values).model_copy(
        update={"database_path": run_directory / DATABASE_FILE, "directories": [dataset_directory / DATA_DIRECTORY]}
    )
    _step(1, f"Run {run_directory.name}: dataset {dataset_name}, model {app_config.embedding_model}")
    return RunSettings(app_config, search_limit, dataset_name, dataset_directory)


def _read_tasks(settings: RunSettings) -> list[Task]:
    """Step 2: read the questions of the dataset.

    Args:
        settings: The settings of the run.

    Returns:
        The tasks in file order.
    """
    tasks = load_tasks(settings.dataset_directory)
    _step(2, f"Read {len(tasks)} questions")
    return tasks


def _load_model(settings: RunSettings, build_model: ModelBuilder) -> EmbeddingModel:
    """Step 3: load the embedding model. For an Ollama model, check first that the server answers and has it.

    Args:
        settings: The settings of the run.
        build_model: Builds the embedding model from the settings.

    Returns:
        The embedding model.
    """
    require_ollama_model(settings.app_config)
    model = build_model(settings.app_config)
    _step(3, f"Loaded model {model.spec.model_id}")
    return model


def _empty_database(run_directory: Path, model_id: str) -> SqliteChunkStore:
    """Step 4: start an empty database of the model in the run folder, after deleting the one of the last run.

    Args:
        run_directory: The run folder.
        model_id: The embedding model of the run.

    Returns:
        The store, which creates the database when the run opens the index of the model.
    """
    store = SqliteChunkStore.open(run_directory / DATABASE_FILE)
    database_path = store.database_path(model_id)
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(f"{database_path}{suffix}").unlink(missing_ok=True)

    _step(4, f"Created an empty database {database_path}")
    return store


def _index_documents(settings: RunSettings, model_index: ModelIndex, model: EmbeddingModel) -> Indexing:
    """Step 5: index the documents of the dataset, with near-duplicate detection when it is on, and time it.

    The time includes the load of the near-duplicate detector, because ostra index loads it too.

    Args:
        settings: The settings of the run.
        model_index: The index of the run database.
        model: The embedding model.

    Returns:
        The number of documents, the seconds and the number of skipped near-duplicate chunks.
    """
    config = settings.app_config
    skipped: list[NearDuplicateChunk] = []
    started = time.perf_counter()
    detector = build_detector(model_index, config.near_duplicate_threshold) if config.near_duplicate_detection else None
    documents = run_indexing(
        chunk_size_tokens=config.chunk_size_tokens,
        chunk_overlap_tokens=config.chunk_overlap_tokens,
        model_index=model_index,
        embedding_model=model,
        sources=build_sources(config),
        detector=detector,
        on_near_duplicate=skipped.append,
        chunking_strategy=config.chunking_strategy,
    )
    indexing = Indexing(documents, round(time.perf_counter() - started, 3), len(skipped))
    _step(5, f"Indexed {documents} documents in {indexing.seconds:.1f} s, skipped {len(skipped)} near-duplicate chunks")
    return indexing


def _ask_questions(search: ChunkSearchService, tasks: list[Task], search_limit: int) -> list[TaskResult]:
    """Step 6: search for each question and find the rank of the document that answers it. Print one line each.

    Args:
        search: The search over the indexed chunks.
        tasks: The tasks to run.
        search_limit: The number of chunks each search returns.

    Returns:
        The result of each task, in task order.
    """
    _step(6, f"Asking {len(tasks)} questions")
    results = [_ask(search, task, search_limit) for task in tasks]
    for result in results:
        mark = "ok  " if result.expected_rank == 1 else "MISS"
        rank = result.expected_rank or "-"
        print(f"      {mark} rank={rank!s:>2} {result.seconds:.3f}s  first={result.first_result}  {result.question}")

    return results


def _save(results_directory: Path, output: RunOutput) -> Path:
    """Step 7: print the scores and save the result in a new file in the results folder.

    Args:
        results_directory: The folder that keeps the results of all runs.
        output: The result of the run.

    Returns:
        The location of the result file.
    """
    path = results_directory / f"{output.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output.to_json(), encoding="utf-8")
    _step(7, f"Scored: {_scores(output.summary)}")
    for group, summary in output.groups.items():
        print(f"      {group:>8}: {_scores(summary)}")

    print(f"      {describe(output.system)}")
    print(f"      Saved {path}")
    return path


def _ask(search: ChunkSearchService, task: Task, search_limit: int) -> TaskResult:
    """Search for the question of one task and find the rank of the expected document.

    The chunks are grouped by document, so a document with three matching chunks counts once, at the position of
    its best chunk.

    Args:
        search: The search over the indexed chunks.
        task: The task to run.
        search_limit: The number of chunks the search returns.

    Returns:
        The time of the search, the first document and the rank of the expected document.
    """
    started = time.perf_counter()
    matches = search.search(query=task.question, limit=search_limit)
    seconds = time.perf_counter() - started
    documents = list(dict.fromkeys(match.title for match in matches))
    return TaskResult(
        id=task.id,
        question=task.question,
        expected=task.expected,
        seconds=round(seconds, 4),
        first_result=documents[0] if documents else None,
        first_distance=round(matches[0].distance, 4) if matches else None,
        expected_rank=expected_rank(documents, task.expected),
        top_documents=documents[:TOP_DOCUMENTS],
        group=task.group,
    )


def _describe_dataset(settings: RunSettings, documents: int, tasks: int) -> dict[str, str | int | None]:
    """Return the dataset block of a result: the name, the language, the fingerprint and the counts."""
    return {
        "name": settings.dataset_name,
        "language": load_language(settings.dataset_directory),
        "fingerprint": dataset_fingerprint(settings.dataset_directory),
        "documents": documents,
        "tasks": tasks,
    }


def _database_bytes(database_path: Path) -> int:
    """Return the size of the model database of a run, with its write-ahead log when one is left."""
    files = [Path(f"{database_path}{suffix}") for suffix in ("", "-wal")]
    return sum(path.stat().st_size for path in files if path.is_file())


def _measure_chunks(indexing: Indexing, database_path: Path, model: EmbeddingModel, chunk_size: int) -> Indexing:
    """Count the stored chunks of a run and measure their model tokens.

    Args:
        indexing: The indexing block of the run so far.
        database_path: The model database of the run, closed.
        model: The embedding model, whose tokenizer counts the tokens.
        chunk_size: The chunk size in tokens that the run used.

    Returns:
        The indexing block with the chunks, over_budget_chunks, max_chunk_tokens and mean_chunk_tokens fields set.
        A chunk is over the budget when it has more tokens than the chunk size.
    """
    with closing(sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)) as connection:
        texts = [text for (text,) in connection.execute("SELECT chunk_text FROM chunks") if text]

    tokens = [model.tokenizer.count_tokens(text) for text in texts]
    return replace(
        indexing,
        chunks=len(tokens),
        over_budget_chunks=sum(count > chunk_size for count in tokens),
        max_chunk_tokens=max(tokens, default=0),
        mean_chunk_tokens=round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
    )


def _describe_config(settings: RunSettings, model: EmbeddingModel) -> dict[str, str | int | bool]:
    """Return the config block of a result: the settings that the run actually used, with the real chunk size."""
    config = settings.app_config
    return {
        "embedding_model": model.spec.model_id,
        "chunk_size_tokens": model.chunk_size_tokens(config.chunk_size_tokens),
        "chunk_overlap_tokens": config.chunk_overlap_tokens,
        "chunking_strategy": config.chunking_strategy.value,
        "search_limit": settings.search_limit,
        "near_duplicate_detection": config.near_duplicate_detection,
        "binary_search": config.binary_search,
    }


if __name__ == "__main__":
    main()
