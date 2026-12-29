import json
import re
import sqlite3
from pathlib import Path

import pytest

from ostra.cli.status_output import format_size, print_status
from ostra.config.app_config import AppConfig
from ostra.documents.document_record import DocumentRecord
from ostra.embedding.embedding_model_registry import BGE_M3, POTION_MULTILINGUAL_128M
from ostra.embedding.providers.ollama_check import OllamaStatus
from ostra.embedding.vector import Vector
from ostra.index.sqlite.sqlite_collection import SqliteCollection
from ostra.index.sqlite.sqlite_index_statistics import indexed_file_counts, read_documents, read_index_statistics
from ostra.index.sqlite.sqlite_vector_store import SqliteVectorStore
from ostra.indexing.embedded_chunk import EmbeddedChunk
from ostra.status.status_service import AppStatus, collect_status

UNREACHABLE = OllamaStatus(reachable=False, error="Failed to connect.")
"""The answer of an Ollama server that does not run."""
CONNECTED_WITH_MODEL = OllamaStatus(reachable=True, model_present=True)
"""The answer of an Ollama server that runs and has the model."""
CONNECTED_WITHOUT_MODEL = OllamaStatus(reachable=True, model_present=False)
"""The answer of an Ollama server that runs but does not have the model."""
OLLAMA_URL = "http://ollama.test:11434"
"""The Ollama address of the test config, so that OLLAMA_BASE_URL in the environment does not change the output."""
POTION_VECTOR = (1.0,) + (0.0,) * (POTION_MULTILINGUAL_128M.dimensions - 1)
"""A vector with the dimensions of the default model."""


def status_for(
    database_path: Path,
    answer: OllamaStatus = UNREACHABLE,
    model_id: str | None = None,
    directories: list[Path] | None = None,
    recursive: bool = False,
    files: list[Path] | None = None,
) -> AppStatus:
    """Collect the status of a config, with a fake Ollama answer."""
    config = AppConfig(
        database_path=database_path,
        directories=directories or [],
        files=files or [],
        recursive=recursive,
        ollama_base_url=OLLAMA_URL,
    )
    return collect_status(config, Path("/config.json"), model_id=model_id, check=lambda url, model: answer)


@pytest.fixture
def potion_index(store: SqliteVectorStore) -> SqliteCollection:
    """Provide the index of the default model, which the status reports on."""
    return store.collection(POTION_MULTILINGUAL_128M, create=True)


def save_file(index: SqliteCollection, name: str, chunk_count: int, model_id: str = "test-model") -> None:
    """Store a file with the given number of chunks in the index of the model."""
    values = POTION_VECTOR if model_id == POTION_MULTILINGUAL_128M.model_id else (1.0, 0.0, 0.0, 0.0)
    chunks = [
        EmbeddedChunk(digest=f"{name}-{n}", text=f"text {n}", embedding=Vector(model_id, values))
        for n in range(chunk_count)
    ]
    record = DocumentRecord(document_id=name, source="filesystem", title=name)
    index.save_document(record, chunks, current_digests={chunk.digest for chunk in chunks})


def text_of(status: AppStatus, capsys: pytest.CaptureFixture[str]) -> str:
    """Print the status as text and return the output."""
    print_status(status, as_json=False)
    return capsys.readouterr().out


def test_read_index_statistics__stored_files__counts_files_and_chunks(
    index: SqliteCollection, database_path: Path
) -> None:
    """Count the files and the chunks of each collection, and the time of the newest chunk."""
    save_file(index, "a.txt", 3)
    save_file(index, "b.txt", 2)

    statistics = {stats.model_id: stats for stats in read_index_statistics(database_path)}

    assert list(statistics) == ["test-model"]
    assert (statistics["test-model"].files, statistics["test-model"].chunks) == (2, 5)
    assert statistics["test-model"].last_indexed is not None


def test_indexed_file_counts__stored_files__counts_files_by_model(index: SqliteCollection, database_path: Path) -> None:
    """Count the files of each collection, by model ID, for the model list of ostra config."""
    save_file(index, "a.txt", 3)
    save_file(index, "b.txt", 2)

    assert indexed_file_counts(database_path) == {"test-model": 2}


def test_indexed_file_counts__unreadable_database__is_left_out(tmp_path: Path) -> None:
    """Leave out a file that is not a database, so that the setup still shows the other models."""
    database_path = tmp_path / "ostra.db"
    database_path.with_name("ostra-broken.db").write_text("not a database")

    assert indexed_file_counts(database_path) == {}


def test_read_index_statistics__any_database__leaves_it_unchanged(index: SqliteCollection, database_path: Path) -> None:
    """Open the database read-only, so that reading changes no byte of it."""
    save_file(index, "a.txt", 1)
    model_database = database_path.with_name("ostra-test-model.db")
    before = model_database.read_bytes()

    read_index_statistics(database_path)

    assert model_database.read_bytes() == before


def test_read_index_statistics__file_that_names_no_model__is_left_out(tmp_path: Path) -> None:
    """Skip a file next to the database path that is not a model database, such as an empty one."""
    sqlite3.connect(tmp_path / "ostra-unrelated.db").close()

    assert read_index_statistics(tmp_path / "ostra.db") == []


def test_read_index_statistics__damaged_database__raises_sqlite_error(tmp_path: Path) -> None:
    """Report a model database that cannot be read, instead of skipping it."""
    (tmp_path / "ostra-potion-multilingual-128m.db").write_text("not a database")

    with pytest.raises(sqlite3.Error):
        read_index_statistics(tmp_path / "ostra.db")


def test_collect_status__no_database__reports_it_and_creates_none(tmp_path: Path) -> None:
    """Report a missing database and leave it missing."""
    status = status_for(tmp_path / "ostra.db")

    assert status.index.database_bytes is None
    assert not (tmp_path / "ostra.db").exists()


def test_collect_status__folders__marks_missing_ones(tmp_path: Path) -> None:
    """Mark each configured folder as found or not found."""
    status = status_for(tmp_path / "ostra.db", directories=[tmp_path, tmp_path / "gone"])

    assert [(folder.path, folder.exists) for folder in status.folders] == [(tmp_path, True), (tmp_path / "gone", False)]


def test_collect_status__ollama_model__checks_the_server_for_the_model(tmp_path: Path) -> None:
    """Ask the server for the Ollama name of an Ollama model."""
    checked: list[tuple[str, str]] = []
    config = AppConfig(database_path=tmp_path / "ostra.db", ollama_base_url="http://gpu:11434")

    def check(url: str, model: str) -> OllamaStatus:
        checked.append((url, model))
        return UNREACHABLE

    status = collect_status(config, tmp_path / "c.json", model_id="bge-m3", check=check)

    assert checked == [("http://gpu:11434", "bge-m3:latest")]
    assert status.ollama.model == "bge-m3:latest"


def test_collect_status__model_in_process__does_not_ask_the_server(tmp_path: Path) -> None:
    """Leave the Ollama server alone when the model runs in the ostra process, so that it cannot slow status down."""

    def fail(url: str, model: str) -> OllamaStatus:
        raise AssertionError("the Ollama server must not be asked")

    config = AppConfig(database_path=tmp_path / "ostra.db", ollama_base_url=OLLAMA_URL)
    status = collect_status(config, tmp_path / "c.json", model_id="potion-multilingual-128m", check=fail)

    assert (status.ollama.base_url, status.ollama.model, status.ollama.status) == (OLLAMA_URL, None, None)


def test_print_status__indexed_files__shows_counts_size_and_current_model(
    potion_index: SqliteCollection, database_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Show the files and chunks of the current model and the database size, and leave out empty indexes."""
    save_file(potion_index, "a.txt", 1200, model_id="potion-multilingual-128m")

    output = text_of(status_for(database_path), capsys)

    assert f"Index       {database_path.parent}, " in output
    assert re.search(r"potion-multilingual-128m +1 file +1,200 chunks +last indexed ", output)
    assert "UTC  (current)" in output
    assert "mxbai-embed-large" not in output


def test_print_status__no_database__says_how_to_create_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Tell the user to run ostra index when there is no database yet."""
    output = text_of(status_for(tmp_path / "ostra.db"), capsys)

    assert "Not created yet. Run ostra index to create it." in output


def test_print_status__folders__shows_count_setting_and_missing_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Show the number of folders, the subfolder setting and which folder is missing."""
    output = text_of(
        status_for(tmp_path / "ostra.db", directories=[tmp_path, tmp_path / "gone"], recursive=True), capsys
    )

    assert "Folders     2 configured, subfolders included" in output
    assert f"{tmp_path / 'gone'} (not found)" in output


def test_print_status__single_files__lists_them_and_marks_missing_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Show the single files of the settings after the folders."""
    present = tmp_path / "a.txt"
    present.write_text("alpha")

    output = text_of(status_for(tmp_path / "ostra.db", files=[present, tmp_path / "gone.txt"]), capsys)

    assert "Files       2 configured" in output
    assert f"{present}\n" in output
    assert f"{tmp_path / 'gone.txt'} (not found)" in output


def test_print_status__no_folders__points_to_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Point to ostra init when no folder is configured."""
    assert "none configured. Add folders with ostra config." in text_of(status_for(tmp_path / "ostra.db"), capsys)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (CONNECTED_WITH_MODEL, "Connected, has bge-m3"),
        (CONNECTED_WITHOUT_MODEL, "Connected, but the server does not have bge-m3. Run: ollama pull bge-m3"),
        (UNREACHABLE, "Not reachable. bge-m3 needs this server. Start Ollama, or check the address."),
    ],
)
def test_print_status__ollama_model__shows_address_and_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], answer: OllamaStatus, expected: str
) -> None:
    """Show the Ollama address and whether the server answers and has the model."""
    output = text_of(status_for(tmp_path / "ostra.db", answer=answer, model_id="bge-m3"), capsys)

    assert f"Ollama      {OLLAMA_URL}" in output
    assert expected in output


def test_print_status__model_in_process__says_ollama_is_not_needed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Say that the current model does not need the Ollama server."""
    output = text_of(status_for(tmp_path / "ostra.db", model_id="potion-multilingual-128m"), capsys)

    assert "Not checked: potion-multilingual-128m does not need Ollama." in output


def test_print_status__json__prints_the_overview_for_scripts(
    potion_index: SqliteCollection, database_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print every field as JSON, with paths as text."""
    save_file(potion_index, "a.txt", 2, model_id="potion-multilingual-128m")

    print_status(status_for(database_path), as_json=True)

    overview = json.loads(capsys.readouterr().out)
    assert overview["index"]["database_path"] == str(database_path)
    potion = overview["index"]["indexes"][-1]
    assert (potion["model_id"], potion["files"], potion["chunks"]) == ("potion-multilingual-128m", 1, 2)
    assert overview["ollama"]["status"] is None


@pytest.mark.parametrize(
    ("size", "expected"), [(512, "512 B"), (2048, "2.0 KB"), (13_000_000, "12.4 MB"), (5 * 1024**4, "5.0 TB")]
)
def test_format_size__sizes__uses_the_largest_fitting_unit(size: int, expected: str) -> None:
    """Write a size with the largest unit that keeps the number at 1 or more."""
    assert format_size(size) == expected


def test_read_documents__stored_files__returns_each_once_with_its_source(
    index: SqliteCollection, database_path: Path
) -> None:
    """Return each file with chunks in the index of the model once, and none for a model without an index."""
    save_file(index, "a.txt", 2)
    save_file(index, "b.txt", 1)

    documents = read_documents(database_path, "test-model")

    assert sorted((d.document_id, d.source) for d in documents) == [("a.txt", "filesystem"), ("b.txt", "filesystem")]
    assert read_documents(database_path, "bge-m3") == []


def test_collect_status__folders_and_index__compares_files_by_path(
    potion_index: SqliteCollection, database_path: Path, tmp_path: Path
) -> None:
    """Count the indexed files, the new files and the indexed files that are gone."""
    notes = tmp_path / "notes"
    notes.mkdir()
    for name in ("kept.txt", "new.md"):
        (notes / name).write_text("text")
    save_file(potion_index, str(notes / "kept.txt"), 1, model_id="potion-multilingual-128m")
    save_file(potion_index, str(notes / "deleted.txt"), 1, model_id="potion-multilingual-128m")

    coverage = status_for(database_path, directories=[notes]).coverage

    assert coverage is not None
    assert (coverage.files_in_folders, coverage.indexed, coverage.not_indexed, coverage.gone) == (2, 1, 1, 1)


def test_collect_status__no_index_for_model__has_no_coverage(tmp_path: Path) -> None:
    """Compare nothing when the current model has no index."""
    assert status_for(tmp_path / "ostra.db", directories=[tmp_path]).coverage is None


def test_print_status__new_and_gone_files__says_what_ostra_index_would_change(
    potion_index: SqliteCollection, database_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Show how many folder files are indexed, which are not yet, and which indexed file is gone."""
    notes = tmp_path / "notes"
    notes.mkdir()
    for name in ("kept.txt", "new.md", "scan.pdf"):
        (notes / name).write_text("text")
    save_file(potion_index, str(notes / "kept.txt"), 1, model_id="potion-multilingual-128m")
    save_file(potion_index, str(notes / "deleted.txt"), 1, model_id="potion-multilingual-128m")

    output = text_of(status_for(database_path, directories=[notes]), capsys)

    assert "Indexed 1 of 3 files in the folders." in output
    assert "2 files not indexed yet (new, or skipped such as scanned PDFs). Run ostra index." in output
    assert "1 file no longer in the folders. Run ostra index to remove it." in output


def test_print_status__all_files_indexed__gives_no_hint(
    potion_index: SqliteCollection, database_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Say only how many files are indexed when the index holds every folder file."""
    (tmp_path / "a.txt").write_text("text")
    save_file(potion_index, str(tmp_path / "a.txt"), 1, model_id="potion-multilingual-128m")

    output = text_of(status_for(database_path, directories=[tmp_path]), capsys)

    assert "Indexed 1 of 1 file in the folders." in output
    assert "Run ostra index" not in output


def test_print_status__several_indexes__lists_the_current_model_first(
    potion_index: SqliteCollection, store: SqliteVectorStore, database_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Put the index of the current model on the first line, before indexes created earlier."""
    save_file(potion_index, "a.txt", 1, model_id="potion-multilingual-128m")
    bge_index = store.collection(BGE_M3, create=True)
    bge_values = (1.0,) + (0.0,) * (BGE_M3.dimensions - 1)
    chunk = EmbeddedChunk(digest="d", text="t", embedding=Vector("bge-m3", bge_values))
    bge_index.save_document(DocumentRecord("b.txt", "filesystem", "b.txt"), [chunk], current_digests={"d"})

    lines = text_of(status_for(database_path, model_id="bge-m3"), capsys).splitlines()

    index_lines = lines[lines.index(next(line for line in lines if line.startswith("Index"))) + 1 :][:2]
    assert index_lines[0].strip().startswith("bge-m3")
    assert index_lines[0].endswith("(current)")
    assert index_lines[1].strip().startswith("potion-multilingual-128m")


def test_collect_status__file_under_missing_folder__is_not_counted_as_gone(
    potion_index: SqliteCollection, database_path: Path, tmp_path: Path
) -> None:
    """Keep the files of a folder that is not found, as ostra index does, instead of calling them gone."""
    drive = tmp_path / "drive"
    save_file(potion_index, str(drive / "a.txt"), 1, model_id="potion-multilingual-128m")

    coverage = status_for(database_path, directories=[drive]).coverage

    assert coverage is not None and coverage.gone == 0


def test_collect_status__file_of_removed_folder__is_counted_as_gone(
    potion_index: SqliteCollection, database_path: Path, tmp_path: Path
) -> None:
    """Count a file of a folder that is no longer configured, because ostra index removes it."""
    (tmp_path / "notes").mkdir()
    save_file(potion_index, str(tmp_path / "old" / "a.txt"), 1, model_id="potion-multilingual-128m")

    coverage = status_for(database_path, directories=[tmp_path / "notes"]).coverage

    assert coverage is not None and coverage.gone == 1


def test_collect_status__no_folders__counts_nothing_as_gone(
    potion_index: SqliteCollection, database_path: Path
) -> None:
    """Count nothing as gone without configured folders, because ostra index then removes nothing."""
    save_file(potion_index, "/gone/a.txt", 1, model_id="potion-multilingual-128m")

    coverage = status_for(database_path).coverage

    assert coverage is not None and coverage.gone == 0


def test_collect_status__damaged_database__reports_it_as_unreadable(tmp_path: Path) -> None:
    """Report a model database that cannot be read instead of failing on it."""
    (tmp_path / "ostra-potion-multilingual-128m.db").write_text("not a database")

    status = status_for(tmp_path / "ostra.db")

    assert status.index.error is not None
    assert status.coverage is None


def test_collect_status__log_file_disappears__counts_it_as_empty(
    potion_index: SqliteCollection, database_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Add up the database files that still exist, when SQLite removes a log file while status reads it."""
    original_stat = Path.stat

    def stat(path: Path, *, follow_symlinks: bool = True) -> object:
        if path.name.endswith("-wal"):
            raise FileNotFoundError(path)
        return original_stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", stat)

    status = status_for(database_path)

    model_database = database_path.with_name("ostra-potion-multilingual-128m.db")
    remaining = [model_database, model_database.with_name(model_database.name + "-shm")]
    assert status.index.database_bytes == sum(original_stat(path).st_size for path in remaining if path.exists())


def test_collect_status__missing_config_file__is_reported(tmp_path: Path) -> None:
    """Say that the config file does not exist yet."""
    assert status_for(tmp_path / "ostra.db").config_exists is False


def test_print_status__missing_config_file__says_the_defaults_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Note that the defaults apply when there is no config file."""
    expected = f"Config      {Path('/config.json')} (not created yet, the defaults apply)"

    assert expected in text_of(status_for(tmp_path / "ostra.db"), capsys)


@pytest.mark.parametrize(("size", "expected"), [(1023, "1023 B"), (1_048_575, "1.0 MB"), (1_048_524, "1023.9 KB")])
def test_format_size__just_below_a_unit__rounds_into_the_next_unit(size: int, expected: str) -> None:
    """Move to the next unit when the rounded number reaches 1024."""
    assert format_size(size) == expected
