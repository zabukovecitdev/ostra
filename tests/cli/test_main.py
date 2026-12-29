import io
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Never

import pytest
from conftest import WordTokenizer, make_fake_model
from pdf_factory import make_pdf
from test_config_wizard import CANCEL, KEEP, ScriptedPrompter

from ostra import index_session
from ostra.cli import commands, main
from ostra.cli.config.prompter import SetupCancelled
from ostra.cli.config.wizard import SetupResult
from ostra.cli.logging_setup import CurrentStderrHandler
from ostra.cli.parser import build_parser
from ostra.cli.progress import ProgressReporter
from ostra.cli.search_output import MAX_SHORT_TEXT_CHARACTERS
from ostra.config.app_config import AppConfig, FileConfig
from ostra.config.constants import NO_DIRECTORIES_MESSAGE
from ostra.embedding.embedding_model import EmbeddingModel
from ostra.embedding.embedding_model_registry import MXBAI_EMBED_LARGE
from ostra.embedding.providers.embedding_provider import EmbeddingProvider
from ostra.embedding.providers.model_download_error import ModelDownloadError
from ostra.embedding.providers.ollama_model_missing_error import OllamaModelMissingError
from ostra.embedding.providers.ollama_unavailable_error import OllamaUnavailableError
from ostra.indexing.processed_document import ProcessedDocument
from ostra.search.search_result import SearchResult

NOTE = " ".join(f"word{number}" for number in range(200))
"""A note of 200 distinct words, which is one chunk."""

KEPT_CHUNKS = "Chunks embedded so far are kept; run ostra config again to save the settings and continue."
"""The sentence that ostra config prints when indexing a model change stopped before the settings were saved."""


class AnswerPrompter:
    """Answer the index question with a fixed answer, or press Ctrl-C."""

    interactive = True

    def __init__(self, answer: bool | None) -> None:
        self._answer = answer
        self.questions: list[str] = []

    def confirm(self, message: str, default: bool = True) -> bool:
        self.questions.append(message)
        if self._answer is None:
            raise SetupCancelled
        return self._answer


class UnavailableOllamaProvider(EmbeddingProvider):
    """Fail like an Ollama provider whose server does not answer."""

    def _embed(self, text: str) -> list[float]:
        """Raise the error of a server that cannot be reached."""
        raise OllamaUnavailableError("http://127.0.0.1:9", self._spec.model_id)


class UndownloadableFastEmbedProvider(EmbeddingProvider):
    """Fail like a FastEmbed provider whose model files cannot be downloaded."""

    def _embed(self, text: str) -> list[float]:
        """Raise the error of a model download without internet access."""
        raise ModelDownloadError(self._spec.model_id, Path("/cache"), "Could not load model from any source.")


class MissingModelOllamaProvider(EmbeddingProvider):
    """Fail like an Ollama provider whose server does not have the model."""

    def _embed(self, text: str) -> list[float]:
        """Raise the error of a server without the model."""
        raise OllamaModelMissingError("http://127.0.0.1:11434", self._spec.model_id, "ollama pull mxbai-embed-large")


@pytest.fixture(autouse=True)
def fake_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the embedding model that main creates with the fake model for every test."""
    monkeypatch.setattr(index_session, "build_embedding_model", lambda config, model_id=None: make_fake_model())


@pytest.fixture(autouse=True)
def working_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Run in an empty temporary folder, so that ostra index without folders indexes nothing of the repository."""
    folder = tmp_path / "cwd"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


def test_main__database_ready__prints_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print that the database is ready and create the database file of the model."""
    database_path = tmp_path / "ostra.db"
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=database_path, directories=[]))

    main.main(["index"])

    assert capsys.readouterr().out.startswith("Database ready.\n")
    assert [path.name for path in tmp_path.glob("ostra-*.db")] == ["ostra-mxbai-embed-large.db"]


def test_main__started__configures_info_logging(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Configure INFO logging when the application starts."""
    basic_config_calls: list[dict] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: basic_config_calls.append(kwargs))
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[]))

    main.main(["index"])

    assert [call["level"] for call in basic_config_calls] == [logging.INFO]


def test_current_stderr_handler__stderr_replaced__writes_to_the_new_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Write to sys.stderr as it is when the record is logged, not as it was when the handler was made."""
    handler = CurrentStderrHandler()
    replacement = io.StringIO()
    monkeypatch.setattr(sys, "stderr", replacement)

    handler.emit(logging.makeLogRecord({"msg": "Loading the model", "levelno": logging.INFO}))

    assert replacement.getvalue() == "Loading the model\n"


def test_main__directories_have_files__prints_no_chunk_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print no text of the indexed files, because the progress bar shows the progress instead."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("alpha\nbeta\n")
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    )
    monkeypatch.chdir(notes)

    main.main(["index"])

    assert "alpha beta" not in capsys.readouterr().out


def test_main__search_flag__prints_stored_chunk_with_its_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print the stored chunk and its file path when the search flag is given."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("alpha beta\n")
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    )
    monkeypatch.chdir(notes)
    main.main(["index"])
    capsys.readouterr()

    main.main(["search", "alpha", "--limit", "1"])

    output = capsys.readouterr().out
    assert f"file={notes / 'a.txt'}" in output
    assert "alpha beta" in output


def test_main__search_flag_without_limit__uses_default_limit() -> None:
    """Use five as the default number of chunks for a search."""
    arguments = build_parser().parse_args(["search", "alpha"])

    assert (arguments.query, arguments.limit) == ("alpha", 5)


def test_main__directory_flag__processes_given_folder_instead_of_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Index the folder from the directory flag and skip the configured folders."""
    configured = tmp_path / "configured"
    given = tmp_path / "given"
    given.mkdir()
    indexed_directories = []
    monkeypatch.setattr(
        main,
        "load_config",
        lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[configured]),
    )
    monkeypatch.setattr(
        commands, "run_indexing", lambda **kwargs: indexed_directories.append(kwargs["sources"][0].directories)
    )

    main.main(["index", "--directory", str(given)])

    assert indexed_directories == [[given]]


def test_main__directory_flag_repeated__processes_every_folder(tmp_path: Path) -> None:
    """Keep every folder when the directory flag is repeated."""
    arguments = build_parser().parse_args(["index", "--directory", "/data/one", "--directory", "~/two"])

    assert arguments.directory == [Path("/data/one"), Path("~/two")]


def test_main__no_command__prints_help_and_does_not_load_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print the help and skip the database when no command is given."""

    def fail_if_called() -> Never:
        raise AssertionError("load_config must not run without a command")

    monkeypatch.setattr(main, "load_config", fail_if_called)

    main.main([])

    assert "COMMAND" in capsys.readouterr().out


def test_main__search__prints_only_results_without_database_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print the similarity, the file and the text of each result, without the database status line."""
    file_path = _index_text(monkeypatch, tmp_path, "alpha beta\n")
    capsys.readouterr()

    main.main(["search", "alpha"])

    assert capsys.readouterr().out == f"match 100%  file={file_path}\nalpha beta\n\n"


def test_main__search_model_never_indexed__exits_with_message(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Exit with a message that says to run ostra index when the model has no database yet, and create none."""
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[]))

    with pytest.raises(SystemExit, match="Error: No index exists for the model .*Run: ostra index"):
        main.main(["search", "alpha"])

    assert list(tmp_path.glob("*.db")) == []


def test_main__search_no_stored_chunks__prints_no_matching_chunks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print a message when the search finds no stored chunks."""
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[]))
    main.main(["index"])
    capsys.readouterr()

    main.main(["search", "alpha"])

    assert capsys.readouterr().out == "No matching chunks.\n"


def test_main__search_long_text__prints_shortened_text_with_ellipsis(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Shorten a chunk text longer than 300 characters and end it with an ellipsis."""
    _index_text(monkeypatch, tmp_path, " ".join(["word"] * 600))
    capsys.readouterr()

    main.main(["search", "word", "--limit", "1"])

    text_line = capsys.readouterr().out.splitlines()[1]
    assert text_line.endswith("...")
    assert len(text_line) <= MAX_SHORT_TEXT_CHARACTERS + len("...")


def test_main__search_full_flag__prints_whole_chunk_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print the whole chunk text, without shortening, when the full flag is given."""
    _index_text(monkeypatch, tmp_path, " ".join(["word"] * 600))
    capsys.readouterr()

    main.main(["search", "word", "--limit", "1", "--full"])

    text_line = capsys.readouterr().out.splitlines()[1]
    assert len(text_line) > MAX_SHORT_TEXT_CHARACTERS
    assert not text_line.endswith("...")


def test_main__search_max_distance_below_distance__hides_all_chunks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Hide every chunk when the largest accepted distance is below the distance of the match."""
    _index_text(monkeypatch, tmp_path, "alpha beta\n")
    capsys.readouterr()

    main.main(["search", "alpha", "--max-distance", "-0.1"])

    assert capsys.readouterr().out == "No matching chunks.\n"


def test_main__search_max_distance_above_distance__keeps_chunk(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Keep the chunk when its distance is within the accepted maximum."""
    file_path = _index_text(monkeypatch, tmp_path, "alpha beta\n")
    capsys.readouterr()

    main.main(["search", "alpha", "--max-distance", "0.5"])

    assert f"file={file_path}" in capsys.readouterr().out


def test_main__search_json_flag__prints_list_with_full_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print the results as a JSON list that holds the file path, the scores and the full text."""
    file_path = _index_text(monkeypatch, tmp_path, " ".join(["word"] * 600))
    capsys.readouterr()

    main.main(["search", "word", "--limit", "2", "--json"])

    chunks = json.loads(capsys.readouterr().out)
    assert len(chunks) == 2
    assert chunks[0]["file_path"] == str(file_path)
    assert chunks[0]["similarity"] == pytest.approx(1.0)
    assert len(chunks[0]["text"]) > MAX_SHORT_TEXT_CHARACTERS


def test_main__search_interactive_flag__browses_chunks_with_their_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Show every matching chunk in the browser, instead of printing them, when --interactive is given."""
    file_path = _index_text(monkeypatch, tmp_path, " ".join(["word"] * 600))
    capsys.readouterr()
    browsed = _record_browse(monkeypatch)

    main.main(["search", "word", "--interactive", "--limit", "2"])

    assert [query for query, _ in browsed] == ["word"]
    assert [result.document.document_id for result in browsed[0][1]] == [str(file_path), str(file_path)]
    assert capsys.readouterr().out == ""


def test_main__search_in_terminal__browses_chunks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Show the browser without a flag when a person runs the search in a terminal."""
    _index_text(monkeypatch, tmp_path, "alpha beta\n")
    browsed = _record_browse(monkeypatch)
    monkeypatch.setattr(commands, "_is_terminal", lambda: True)

    main.main(["search", "alpha"])

    assert len(browsed) == 1


@pytest.mark.parametrize("flags", [["--full"], ["--json"], ["--no-interactive"], ["--interactive", "--json"]])
def test_main__search_in_terminal_with_print_flag__prints_chunks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, flags: list[str]
) -> None:
    """Print the chunks in a terminal when --full, --json or --no-interactive asks for them."""
    _index_text(monkeypatch, tmp_path, "alpha beta\n")
    capsys.readouterr()
    browsed = _record_browse(monkeypatch)
    monkeypatch.setattr(commands, "_is_terminal", lambda: True)

    main.main(["search", "alpha", *flags])

    assert browsed == []
    assert "alpha beta" in capsys.readouterr().out


def test_main__search_max_distance_option__parses_float() -> None:
    """Read the maximum distance as a number."""
    arguments = build_parser().parse_args(["search", "alpha", "--max-distance", "0.4"])

    assert arguments.max_distance == 0.4


def test_main__index_all_without_configured_folders__prints_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, config_file: Path
) -> None:
    """Tell the user how to add folders when --all finds none, and leave the config file alone."""
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))

    main.main(["index", "--all"])

    assert capsys.readouterr().out == f"Database ready.\n{NO_DIRECTORIES_MESSAGE}\n"
    assert not config_file.exists()


def test_main__index_all_with_folder__exits_with_status_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Refuse --all together with folders, because --all means every configured folder."""
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))

    with pytest.raises(SystemExit) as error:
        main.main(["index", "--all", str(tmp_path)])

    assert error.value.code == 2
    assert "ostra index: --all cannot be combined with folders" in capsys.readouterr().err


def test_main__index_in_new_folder__indexes_only_it_and_adds_it_to_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, config_file: Path
) -> None:
    """Index the current folder instead of the configured folders, and add it after them in the config file."""
    configured = tmp_path / "configured"
    config_file.parent.mkdir()
    config_file.write_text(json.dumps({"directories": [str(configured)]}))
    indexed_directories = []
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[configured])
    )
    monkeypatch.setattr(
        commands, "run_indexing", lambda **kwargs: indexed_directories.append(kwargs["sources"][0].directories)
    )

    main.main(["index"])

    current_folder = Path.cwd()
    assert indexed_directories == [[current_folder]]
    assert json.loads(config_file.read_text())["directories"] == [str(configured), str(current_folder)]
    assert f"Added the folder to the config file: {current_folder}" in capsys.readouterr().out


def test_main__index_in_configured_folder__does_not_add_it_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, config_file: Path
) -> None:
    """Leave the config file and the output without the added message when the folder is already in the list."""
    current_folder = Path.cwd()
    config_file.parent.mkdir()
    config_file.write_text(json.dumps({"directories": [str(current_folder)]}))
    before = config_file.read_text()
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[current_folder])
    )
    monkeypatch.setattr(commands, "run_indexing", lambda **kwargs: None)

    main.main(["index"])

    assert config_file.read_text() == before
    assert "Added" not in capsys.readouterr().out


def test_main__index_with_directory_flag__adds_folder_to_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_file: Path
) -> None:
    """Add the folder from the directory flag to the config file, so that ostra init indexes it later too."""
    given = tmp_path / "given"
    given.mkdir()
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))
    monkeypatch.setattr(commands, "run_indexing", lambda **kwargs: None)

    main.main(["index", "--directory", str(given)])

    assert json.loads(config_file.read_text())["directories"] == [str(given)]


def test_main__index_with_relative_folder__saves_absolute_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_file: Path
) -> None:
    """Save the absolute path of a relative folder, so that the config file means the same folder anywhere."""
    (Path.cwd() / "notes").mkdir()
    indexed_directories = []
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))
    monkeypatch.setattr(
        commands, "run_indexing", lambda **kwargs: indexed_directories.append(kwargs["sources"][0].directories)
    )

    main.main(["index", "notes"])

    absolute = Path.cwd() / "notes"
    assert indexed_directories == [[absolute]]
    assert json.loads(config_file.read_text())["directories"] == [str(absolute)]


def test_main__index_with_missing_folder__exits_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, config_file: Path
) -> None:
    """Stop with status 2 and leave the config file alone when a given path is not a folder."""
    missing = tmp_path / "missing"
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))

    with pytest.raises(SystemExit) as error:
        main.main(["index", "--directory", str(missing)])

    assert error.value.code == 2
    assert f"ostra index: not an existing folder: {missing}" in capsys.readouterr().err
    assert not config_file.exists()


def test_main__index_file__stores_only_it_and_adds_it_to_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, config_file: Path
) -> None:
    """Index one file, save it in the files list, and leave the other files of its folder out."""
    file = Path.cwd() / "given.txt"
    file.write_text("alpha beta")
    (Path.cwd() / "other.txt").write_text("gamma")
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))

    main.main(["index", "given.txt"])

    output = capsys.readouterr().out
    saved = json.loads(config_file.read_text())
    assert f"Added the file to the config file: {file}" in output
    assert "Indexed 1 file" in output
    assert (saved["directories"], saved["files"]) == ([], [str(file)])


def test_main__index_file_of_configured_folder__is_not_added(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_file: Path
) -> None:
    """Leave the config file alone when a configured folder already offers the file."""
    (Path.cwd() / "given.txt").write_text("alpha")
    config = AppConfig(database_path=tmp_path / "ostra.db", directories=[Path.cwd()])
    monkeypatch.setattr(main, "load_config", lambda: config)

    main.main(["index", "given.txt"])

    assert not config_file.exists()


@pytest.mark.parametrize(
    ("name", "message"),
    [("photo.png", "not a supported file (.txt, .md, .csv, .pdf)"), ("gone.txt", "not an existing folder or file")],
)
def test_main__index_file_that_cannot_be_read__exits_and_saves_nothing(
    name: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    config_file: Path,
) -> None:
    """Stop with status 2 for a missing file or a file type that ostra does not read."""
    (Path.cwd() / "photo.png").write_bytes(b"")
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))

    with pytest.raises(SystemExit) as error:
        main.main(["index", name])

    assert error.value.code == 2
    assert f"ostra index: {message}: {name}" in capsys.readouterr().err
    assert not config_file.exists()


def test_main__search_with_file__prints_only_its_chunks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Search one indexed file by a relative path."""
    (Path.cwd() / "a.txt").write_text("alpha")
    (Path.cwd() / "b.txt").write_text("beta")
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))
    main.main(["index"])
    capsys.readouterr()

    main.main(["search", "alpha", "b.txt"])

    output = capsys.readouterr().out
    assert f"file={Path.cwd() / 'b.txt'}" in output
    assert "a.txt" not in output


@pytest.mark.parametrize(("name", "message"), [("new.txt", "is not in the index"), (".", "is a folder")])
def test_main__search_with_file_not_indexed__exits_with_message(
    name: str, message: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Say why nothing can be found, instead of printing no matching chunks."""
    (Path.cwd() / "a.txt").write_text("alpha")
    monkeypatch.setattr(main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db"))
    main.main(["index"])

    with pytest.raises(SystemExit, match=message):
        main.main(["search", "alpha", name])


def test_main__positional_folders__are_combined_with_directory_flag() -> None:
    """Keep the positional folders first, then the folders from the directory flag."""
    arguments = build_parser().parse_args(["index", "/data/one", "~/two", "--directory", "/data/three"])

    assert arguments.paths == [Path("/data/one"), Path("~/two")]
    assert arguments.directory == [Path("/data/three")]


def test_main__positional_folder_with_recursive__parses_both() -> None:
    """Accept the recursive flag after a positional folder."""
    arguments = build_parser().parse_args(["index", "/data/notes", "--recursive"])

    assert arguments.paths == [Path("/data/notes")]
    assert arguments.recursive is True


def test_main__no_recursive_flag__overrides_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse --no-recursive as False and leave the option unset when it is not given."""
    assert build_parser().parse_args(["index", "--no-recursive"]).recursive is False
    assert build_parser().parse_args(["index"]).recursive is None


def test_main__config__runs_setup_without_opening_the_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run the setup and skip load_config and the index, which the setup does not need."""
    setup_calls = []

    def fail_if_called() -> Never:
        raise AssertionError("load_config must not run for init")

    monkeypatch.setattr(main, "load_config", fail_if_called)
    monkeypatch.setattr(commands, "default_config_path", lambda: tmp_path / "config.json")
    monkeypatch.setattr(
        commands,
        "run_setup",
        lambda prompter, path, **kwargs: (
            setup_calls.append(path)
            or SetupResult(AppConfig(), (), "potion-multilingual-128m", index_now=False, had_config_file=False)
        ),
    )

    main.main(["config", "--defaults"])

    assert setup_calls == [tmp_path / "config.json"]


def test_main__config_without_terminal__exits_with_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop with a hint when the input is not a terminal and --defaults is not given."""
    monkeypatch.setattr(commands.sys.stdin, "isatty", lambda: False)

    with pytest.raises(SystemExit, match="ostra config --defaults"):
        main.main(["config"])


def test_main__config_defaults__writes_config_and_does_not_index(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Write the config file with the given folder, index nothing and remind the user to run ostra index."""
    config_path = tmp_path / "config.json"
    notes = tmp_path / "notes"
    notes.mkdir()
    monkeypatch.setattr(commands, "default_config_path", lambda: config_path)
    monkeypatch.setattr(commands, "open_index", lambda *args, **kwargs: pytest.fail("must not index"))

    main.main(["config", "--defaults", "--directory", str(notes)])

    assert json.loads(config_path.read_text())["directories"] == [str(notes)]
    assert "Run ostra index to apply the changes (folders)." in capsys.readouterr().out


def test_main__init_alias__runs_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Run the same setup for the old init name as for config, with the same output."""
    config_path = tmp_path / "config.json"
    notes = tmp_path / "notes"
    notes.mkdir()
    monkeypatch.setattr(commands, "default_config_path", lambda: config_path)
    monkeypatch.setattr(commands, "open_index", lambda *args, **kwargs: pytest.fail("must not index"))

    main.main(["init", "--defaults", "--directory", str(notes)])

    assert json.loads(config_path.read_text())["directories"] == [str(notes)]
    assert "Run ostra index to apply the changes (folders)." in capsys.readouterr().out


def test_main__config_ctrl_c_in_menu__saves_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Return without a traceback and save nothing when the user presses Ctrl-C in the menu."""
    _run_config(monkeypatch, tmp_path, [CANCEL])

    assert _saved_model(tmp_path) == "bge-m3"
    assert not (tmp_path / "file.db").exists()


def test_main__config_index_now_uses_environment_like_ostra_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Index into the database of OSTRA_DATABASE_PATH, as ostra index and ostra search do."""
    monkeypatch.setenv("OSTRA_DATABASE_PATH", str(tmp_path / "env.db"))

    _run_config(monkeypatch, tmp_path, _add_folder_answers(tmp_path, "index_now"))

    assert [path.name for path in tmp_path.glob("env-*.db")] == ["env-mxbai-embed-large.db"]
    assert list(tmp_path.glob("file*.db")) == []


def test_main__config_index_now_server_down__prints_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print a short message instead of a traceback when the embedding server cannot be reached."""

    def refuse(**kwargs: object) -> Never:
        raise ConnectionError("Failed to connect to Ollama.")

    monkeypatch.setattr(commands, "run_indexing", refuse)

    _run_config(monkeypatch, tmp_path, _add_folder_answers(tmp_path, "index_now"))

    assert "Indexing stopped: Failed to connect to Ollama." in capsys.readouterr().out


def test_main__config_model_change_index_now__indexes_before_saving(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Index with the new model while the config file still holds the old one, then save the new model."""
    models_seen_while_indexing: list[str] = []
    monkeypatch.setattr(
        commands,
        "run_indexing",
        lambda **kwargs: models_seen_while_indexing.append(_saved_model(tmp_path)),
    )

    _run_config(monkeypatch, tmp_path, ["model", "potion-multilingual-128m", "save", "index_now"])

    assert models_seen_while_indexing == ["bge-m3"]
    assert _saved_model(tmp_path) == "potion-multilingual-128m"


def test_main__config_model_change_index_fails__keeps_old_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Keep the old model in the config file when indexing with the new model fails."""

    def refuse(**kwargs: object) -> Never:
        raise ConnectionError("Failed to connect to Ollama.")

    monkeypatch.setattr(commands, "run_indexing", refuse)

    _run_config(monkeypatch, tmp_path, ["model", "potion-multilingual-128m", "save", "index_now"])

    output = capsys.readouterr().out
    assert _saved_model(tmp_path) == "bge-m3"
    assert "Indexing stopped: Failed to connect to Ollama." in output
    assert f"The settings were not saved, so ostra still uses bge-m3. {KEPT_CHUNKS}" in output


def test_main__config_model_change_ctrl_c_while_indexing__keeps_old_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Keep the old model in the config file when the user presses Ctrl-C while indexing with the new model."""

    def interrupt(**kwargs: object) -> Never:
        raise KeyboardInterrupt

    monkeypatch.setattr(commands, "run_indexing", interrupt)

    _run_config(monkeypatch, tmp_path, ["model", "potion-multilingual-128m", "save", "index_now"])

    output = capsys.readouterr().out
    assert _saved_model(tmp_path) == "bge-m3"
    assert "Indexing stopped.\n" in output
    assert "The settings were not saved, so ostra still uses bge-m3." in output


def test_main__config_model_change_index_now_uses_environment_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Index a model change into the database of OSTRA_DATABASE_PATH, and save the file's database path."""
    monkeypatch.setenv("OSTRA_DATABASE_PATH", str(tmp_path / "env.db"))
    monkeypatch.setattr(commands, "run_indexing", lambda **kwargs: 0)
    opened: list[Path] = []
    real_open_index = commands.open_index

    def record_open(config: AppConfig, **kwargs: object) -> object:
        opened.append(config.database_path)
        return real_open_index(config, **kwargs)

    monkeypatch.setattr(commands, "open_index", record_open)

    _run_config(monkeypatch, tmp_path, ["model", "potion-multilingual-128m", "save", "index_now"])

    assert opened == [tmp_path / "env.db"]
    assert json.loads((tmp_path / "config.json").read_text())["database_path"] == str(tmp_path / "file.db")


def test_main__config_without_model_change_ctrl_c_while_indexing__says_settings_are_saved(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Keep the saved settings and print how to continue when Ctrl-C stops indexing a change that is not a model."""

    def interrupt(**kwargs: object) -> Never:
        raise KeyboardInterrupt

    monkeypatch.setattr(commands, "run_indexing", interrupt)

    _run_config(monkeypatch, tmp_path, _add_folder_answers(tmp_path, "index_now"))

    assert "Indexing stopped. The settings are saved; run ostra index to continue.\n" in capsys.readouterr().out
    assert json.loads((tmp_path / "config.json").read_text())["directories"][-1] == str(tmp_path / "more")


def test_index_then_save__first_run_index_fails__says_nothing_was_saved_and_no_model_used(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Do not name a previous model on a first run, because no config file existed before."""

    def refuse(**kwargs: object) -> Never:
        raise ConnectionError("Failed to connect to Ollama.")

    monkeypatch.setattr(commands, "run_indexing", refuse)
    config_path = tmp_path / "config.json"

    commands._index_then_save(_first_run_result(tmp_path), config_path)

    output = capsys.readouterr().out
    assert "Indexing stopped: Failed to connect to Ollama." in output
    assert f"The settings were not saved. {KEPT_CHUNKS}" in output
    assert output.count("Indexing stopped") == 1
    assert "still uses" not in output
    assert not config_path.exists()


def test_index_then_save__first_run_ctrl_c_while_indexing__prints_one_stop_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print the first-run message alone when the user presses Ctrl-C, without a second stop line."""

    def interrupt(**kwargs: object) -> Never:
        raise KeyboardInterrupt

    monkeypatch.setattr(commands, "run_indexing", interrupt)
    config_path = tmp_path / "config.json"

    commands._index_then_save(_first_run_result(tmp_path), config_path)

    assert capsys.readouterr().out == f"Indexing stopped.\nThe settings were not saved. {KEPT_CHUNKS}\n"
    assert not config_path.exists()


def test_main__config_defaults_invalid_config__exits_with_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exit with an error status when --defaults cannot read the existing config file."""
    config_path = tmp_path / "config.json"
    config_path.write_text("not json")
    monkeypatch.setattr(commands, "default_config_path", lambda: config_path)

    with pytest.raises(SystemExit) as raised:
        main.main(["config", "--defaults"])

    assert raised.value.code == 1
    assert config_path.read_text() == "not json"


def test_main__config_nothing_changed__asks_no_index_question(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Ask nothing about indexing and index nothing when no setting changed."""
    prompter = _run_config(monkeypatch, tmp_path, ["save", "save"])

    assert prompter.finished()
    assert "What now?" not in prompter.questions
    assert not (tmp_path / "file.db").exists()


def test_main__config_index_later__prints_reminder(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Save a model change, remind the user to run ostra index, and warn that the new model finds nothing yet."""
    _run_config(monkeypatch, tmp_path, ["model", "potion-multilingual-128m", "save", "index_later"])

    output = capsys.readouterr().out
    assert _saved_model(tmp_path) == "potion-multilingual-128m"
    assert "Run ostra index to apply the changes (model)." in output
    assert "Searches with the new model find nothing until then." in output
    assert not (tmp_path / "file.db").exists()


def test_main__config_invalid_environment_value__prints_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print a short message instead of a traceback when an OSTRA_ variable is not valid."""
    monkeypatch.setenv("OSTRA_CHUNK_SIZE_TOKENS", "abc")

    _run_config(monkeypatch, tmp_path, ["database", False, str(tmp_path / "new.db"), "save", "index_now"])

    output = capsys.readouterr().out
    assert "Indexing stopped:" in output
    assert "Fix the problem, then run ostra index." in output


def test_main__config_setting_argument__is_optional_and_checked() -> None:
    """Accept one of the four settings as the shortcut of ostra config, and nothing else."""
    assert build_parser().parse_args(["config", "chunks"]).setting == "chunks"
    assert build_parser().parse_args(["config"]).setting is None

    with pytest.raises(SystemExit):
        build_parser().parse_args(["config", "nonsense"])


def test_main__config_missing_directory__exits_with_status_2_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Stop before any question when a --directory path is not a folder."""
    config_path = tmp_path / "config.json"
    monkeypatch.setattr(commands, "default_config_path", lambda: config_path)

    with pytest.raises(SystemExit) as raised:
        main.main(["config", "--defaults", "--directory", str(tmp_path / "typo")])

    assert raised.value.code == 2
    assert "typo" in capsys.readouterr().err
    assert not config_path.exists()


def test_main__pdf_in_folder__indexed_and_found_by_search(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Index the text of a PDF file and find it with a search."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "paper.pdf").write_bytes(make_pdf(["alpha beta"]))
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    )
    main.main(["index", "--all"])
    capsys.readouterr()

    main.main(["search", "alpha", "--limit", "1", "--no-interactive"])

    output = capsys.readouterr().out
    assert f"file={notes / 'paper.pdf'}" in output
    assert "alpha beta" in output


def test_main__index_two_almost_identical_files__stores_both(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Store a file that differs from another one in a single word, so that a search can find it."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text(NOTE)
    (notes / "b.txt").write_text(NOTE.replace("word100 ", "changed100 "))
    config = AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    monkeypatch.setattr(main, "load_config", lambda: config)

    main.main(["index", "--all"])

    assert capsys.readouterr().out == f"Database ready.\n✓ {notes / 'a.txt'}\n✓ {notes / 'b.txt'}\nIndexed 2 files.\n"
    with index_session.open_index(config) as session:
        assert session.collection.stored_digests(str(notes / "b.txt"))


def test_main__search_text_in_two_files__prints_it_once_with_both_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print a text that two files share as one result that names both, in the text and in the JSON output."""
    notes = tmp_path / "notes"
    notes.mkdir()
    for name in ("a.txt", "b.txt"):
        (notes / name).write_text("alpha beta")
    config = AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    monkeypatch.setattr(main, "load_config", lambda: config)
    main.main(["index", "--all"])
    capsys.readouterr()

    main.main(["search", "alpha"])
    text = capsys.readouterr().out
    main.main(["search", "alpha", "--json"])
    results = json.loads(capsys.readouterr().out)

    assert text == f"match 100%  file={notes / 'a.txt'}\n  also in file={notes / 'b.txt'}\nalpha beta\n\n"
    assert [(result["file_path"], result["also_in"]) for result in results] == [
        (str(notes / "a.txt"), [str(notes / "b.txt")])
    ]


def test_main__search_ollama_unavailable__exits_with_message_naming_the_address(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """End the search with a message that names the Ollama address, not a traceback."""
    _index_text(monkeypatch, tmp_path, "alpha beta\n")
    _use_unavailable_ollama(monkeypatch)

    with pytest.raises(SystemExit) as raised:
        main.main(["search", "alpha", "--no-interactive"])

    assert str(raised.value.code).startswith("Error: Ollama is not available at http://127.0.0.1:9.")
    assert "mxbai-embed-large" in str(raised.value.code)


def test_main__index_ollama_unavailable__exits_with_message_naming_the_address(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End the indexing with the same message when the Ollama server does not answer."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("alpha beta\n")
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    )
    _use_unavailable_ollama(monkeypatch)

    with pytest.raises(SystemExit, match="Ollama is not available at http://127.0.0.1:9"):
        main.main(["index", "--all"])


def test_main__index_model_download_fails__exits_with_message_instead_of_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End the indexing with a message that names the model and Hugging Face when the model cannot be downloaded."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("alpha beta\n")
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    )
    spec = MXBAI_EMBED_LARGE
    model = EmbeddingModel(spec=spec, provider=UndownloadableFastEmbedProvider(spec), tokenizer=WordTokenizer())
    monkeypatch.setattr(index_session, "build_embedding_model", lambda config, model_id=None: model)

    with pytest.raises(SystemExit) as raised:
        main.main(["index", "--all"])

    message = str(raised.value.code)
    assert message.startswith("Error: The embedding model mxbai-embed-large could not be loaded:")
    assert "huggingface.co" in message


def test_main__search_ollama_model_missing__exits_with_pull_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End the search with a message that gives the pull command, not a traceback."""
    _index_text(monkeypatch, tmp_path, "alpha beta\n")
    spec = MXBAI_EMBED_LARGE
    model = EmbeddingModel(spec=spec, provider=MissingModelOllamaProvider(spec), tokenizer=WordTokenizer())
    monkeypatch.setattr(index_session, "build_embedding_model", lambda config, model_id=None: model)

    with pytest.raises(SystemExit) as raised:
        main.main(["search", "alpha", "--no-interactive"])

    assert str(raised.value.code) == (
        "Error: The Ollama server at http://127.0.0.1:11434 does not have the model mxbai-embed-large. "
        "Download it on that server with: ollama pull mxbai-embed-large"
    )


def test_main__status__prints_overview_without_creating_config_or_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Print the overview and create neither the config file nor the database."""
    config_path = tmp_path / "config" / "config.json"
    monkeypatch.setattr(commands, "default_config_path", lambda: config_path)
    monkeypatch.setenv("OSTRA_DATABASE_PATH", str(tmp_path / "ostra.db"))

    main.main(["status"])

    output = capsys.readouterr().out
    assert output.startswith("Config      ")
    assert "Not created yet. Run ostra index to create it." in output
    assert not config_path.exists()
    assert not (tmp_path / "ostra.db").exists()


def test_main__status_with_ollama_model_variable__does_not_fail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Ignore the old OLLAMA_MODEL variable, which only index and search reject."""
    monkeypatch.setattr(commands, "default_config_path", lambda: tmp_path / "config.json")
    monkeypatch.setenv("OSTRA_DATABASE_PATH", str(tmp_path / "ostra.db"))
    monkeypatch.setenv("OLLAMA_MODEL", "old-model")

    main.main(["status", "--model", "potion-multilingual-128m"])

    assert "Not checked: potion-multilingual-128m does not need Ollama." in capsys.readouterr().out


def test_main__index_twice__second_run_lists_no_file_and_says_up_to_date(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """List no file on a run over an indexed folder, only the summary."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.txt").write_text("alpha beta\n")
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    )
    main.main(["index", "--all"])
    capsys.readouterr()

    main.main(["index", "--all"])

    assert capsys.readouterr().out.splitlines()[-1] == "Nothing to index: 1 file up to date."


def test_main__sigterm_during_index__stops_after_the_file_and_removes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Finish the current file on SIGTERM, keep the files that the run did not reach, and exit with 143."""
    notes = tmp_path / "notes"
    notes.mkdir()
    for name in ("a.txt", "b.txt", "c.txt"):
        (notes / name).write_text(f"{name} alpha beta\n")
    config = AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    monkeypatch.setattr(main, "load_config", lambda: config)
    main.main(["index", "--all"])
    capsys.readouterr()
    (notes / "a.txt").write_text("a.txt changed\n")
    processed = ProgressReporter.document_processed

    def processed_then_terminated(progress: ProgressReporter, document: ProcessedDocument) -> None:
        processed(progress, document)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(ProgressReporter, "document_processed", processed_then_terminated)

    with pytest.raises(SystemExit) as raised:
        main.main(["index", "--all", "--reindex"])

    assert raised.value.code == 143
    output = capsys.readouterr().out
    assert "Indexed 1 file." in output
    assert "Stopped before the end." in output
    with index_session.open_index(config) as session:
        assert {document.document_id for document in session.collection.stored_documents()} == {
            str(notes / name) for name in ("a.txt", "b.txt", "c.txt")
        }


def _run_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answers: list[object]) -> ScriptedPrompter:
    """Run ostra config on a config file with one folder and the bge-m3 model, and answer its questions."""
    notes = tmp_path / "notes"
    notes.mkdir(exist_ok=True)
    (notes / "a.txt").write_text("alpha beta\n")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "directories": [str(notes)],
                "embedding_model": "bge-m3",
                "database_path": str(tmp_path / "file.db"),
            }
        )
    )
    monkeypatch.setattr(commands.sys.stdin, "isatty", lambda: True)
    prompter = ScriptedPrompter(answers)
    monkeypatch.setattr(commands, "questionary_prompter", lambda: prompter)
    monkeypatch.setattr(commands, "default_config_path", lambda: tmp_path / "config.json")
    main.main(["config"])
    return prompter


def _add_folder_answers(tmp_path: Path, save_choice: str) -> list[object]:
    """Answer the menu by adding one folder, and the save step with the given choice."""
    more = tmp_path / "more"
    more.mkdir(exist_ok=True)
    return ["folders", KEEP, str(more), "", KEEP, "save", save_choice]


def _saved_model(tmp_path: Path) -> str:
    """Return the embedding model that the config file holds."""
    return json.loads((tmp_path / "config.json").read_text())["embedding_model"]


def _first_run_result(tmp_path: Path, index_now: bool = True) -> SetupResult:
    """Return the answers of a first setup that changes the model and chooses to index now."""
    notes = tmp_path / "notes"
    notes.mkdir(exist_ok=True)
    config = FileConfig(directories=[notes], embedding_model="bge-m3")
    return SetupResult(
        config=config,
        index_changes=("model",),
        previous_model="potion-multilingual-128m",
        index_now=index_now,
        had_config_file=False,
    )


def _index_text(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str) -> Path:
    """Index one text file into a SQLite database and return the path of the file."""
    notes = tmp_path / "notes"
    notes.mkdir()
    file_path = notes / "a.txt"
    file_path.write_text(text)
    monkeypatch.setattr(
        main, "load_config", lambda: AppConfig(database_path=tmp_path / "ostra.db", directories=[notes])
    )
    monkeypatch.chdir(notes)
    main.main(["index"])
    return file_path


def _record_browse(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[SearchResult]]]:
    """Replace the search browser with a recorder, and return the query and chunks of each call."""
    browsed: list[tuple[str, list[SearchResult]]] = []
    monkeypatch.setattr(commands, "browse", lambda query, results: browsed.append((query, results)))
    return browsed


def _use_unavailable_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the embedding model with one whose Ollama server does not answer."""
    spec = MXBAI_EMBED_LARGE
    model = EmbeddingModel(spec=spec, provider=UnavailableOllamaProvider(spec), tokenizer=WordTokenizer())
    monkeypatch.setattr(index_session, "build_embedding_model", lambda config, model_id=None: model)
