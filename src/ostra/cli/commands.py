import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import NoReturn

import httpx
from ollama import ResponseError

from ostra.cli.config.prompter import DefaultsPrompter, Prompter
from ostra.cli.config.wizard import SetupResult, run_setup
from ostra.cli.graceful_stop import GracefulStop
from ostra.cli.progress import ProgressReporter
from ostra.cli.search_output import SearchOutputOptions, print_search_results
from ostra.cli.status_output import print_status
from ostra.config.app_config import AppConfig
from ostra.config.config_repository import (
    add_directory,
    add_file,
    default_config_path,
    load_config,
    save_config,
    with_environment,
)
from ostra.config.constants import NO_DIRECTORIES_MESSAGE, STOPPED_EARLY_MESSAGE
from ostra.documents.document_source import DocumentSource
from ostra.documents.file_readers import FILE_READERS
from ostra.documents.file_system_source import FileSystemSource, is_supported_file
from ostra.documents.source_factory import build_sources
from ostra.index.collection import WritableCollection
from ostra.index_session import IndexSession, open_index
from ostra.indexing.document_cleanup import remove_missing_documents
from ostra.indexing.indexing_service import run_indexing
from ostra.search.chunk_search_service import ChunkSearchService
from ostra.search.search_result import SearchResult
from ostra.status.status_service import collect_status

_INDEX_ERRORS = (ConnectionError, httpx.HTTPError, ResponseError, ValueError, sqlite3.Error)
"""The errors that stop an indexing run of ostra config with a message instead of a traceback."""


def apply_database_override(config: AppConfig, database: Path | None) -> AppConfig:
    """Replace the database location of the config file with the one given on the command line.

    Args:
        config: The application settings.
        database: The database file from the --database option, or None to keep the configured one.

    Returns:
        The settings with the database path of the option, or the unchanged settings.
    """
    if database is None:
        return config

    return config.model_copy(update={"database_path": database.expanduser()})


def run_index(arguments: argparse.Namespace, config: AppConfig, session: IndexSession) -> None:
    """Embed and store the new or changed chunks of the given folders and files, or else of the current folder.

    With --all, index every configured folder and file, and remove the files that are no longer configured.

    Args:
        arguments: The parsed index arguments.
        config: The application settings.
        session: The open embedding model and its index.

    Raises:
        SystemExit: With status 2 when a given path is not a folder or a supported file, or when --all comes with
            paths.
    """
    print("Database ready.")
    _check_index_paths(arguments)
    if arguments.all and not (config.directories or config.files):
        print(NO_DIRECTORIES_MESSAGE)
        return

    directories, files = ([], []) if arguments.all else _paths_to_index(arguments)
    _add_to_config(directories, files, config)
    sources = build_sources(config, directories=directories, recursive=arguments.recursive, files=files)
    _index_with_progress(config, session, sources, reindex=arguments.reindex)


def run_config(arguments: argparse.Namespace) -> None:
    """Ask the setup questions, save the settings and index the folders when the user asks for it.

    Args:
        arguments: The parsed config arguments.

    Raises:
        SystemExit: When the questions cannot be asked, because the input is not a terminal; with status 2 when a
            --directory path is not a folder; with status 1 when --defaults cannot save the settings.
    """
    if not (arguments.defaults or sys.stdin.isatty()):
        raise SystemExit("ostra config needs a terminal. Use ostra config --defaults, or edit the config file.")

    given = arguments.directory or []
    _require_folders(given, command="ostra config")
    prompter: Prompter = DefaultsPrompter() if arguments.defaults else questionary_prompter()
    config_path = default_config_path()
    result = run_setup(prompter, config_path, directories=given, shortcut=arguments.setting)
    if result is None:
        if arguments.defaults:
            raise SystemExit(1)
        return

    _apply_result(result, config_path)


def run_status(arguments: argparse.Namespace) -> None:
    """Print an overview of the settings, the index and the Ollama connection, without changing anything.

    A missing config file is not created: the default settings and the OSTRA_ environment variables apply.

    Args:
        arguments: The parsed status arguments.
    """
    config_path = default_config_path()
    settings = load_config(config_path) if config_path.is_file() else AppConfig()
    config = apply_database_override(settings, arguments.database)
    print_status(collect_status(config, config_path, model_id=arguments.model), as_json=arguments.json)


def run_search(arguments: argparse.Namespace, config: AppConfig, session: IndexSession) -> None:
    """Search the index: browse the closest chunks and open their files, or print them, nearest first.

    Args:
        arguments: The parsed search arguments.
        config: The application settings.
        session: The open embedding model and its index.

    Raises:
        SystemExit: With status 1 when the file to search in is not in the index.
    """
    binary_search = config.binary_search if arguments.binary_search is None else arguments.binary_search
    service = ChunkSearchService(
        embedding_provider=session.embedding_model.provider,
        collection=session.collection,
        binary_search=binary_search,
    )
    if arguments.file is None:
        results = service.search(arguments.query, arguments.limit, arguments.max_distance)
    else:
        document_id = _indexed_document_id(session.collection, arguments.file)
        results = service.search_document(arguments.query, document_id, arguments.limit, arguments.max_distance)
    if _should_browse(arguments):
        browse(arguments.query, results)
        return

    print_search_results(results, SearchOutputOptions(full_text=arguments.full, as_json=arguments.json))


def questionary_prompter() -> Prompter:
    """Return the prompter that asks in the terminal, and import questionary only now, because it is slow to import.

    Returns:
        The questionary prompter.
    """
    from ostra.cli.config.questionary_prompter import QuestionaryPrompter

    return QuestionaryPrompter()


def browse(query: str, results: list[SearchResult]) -> None:
    """Show the chunks in the full-screen list, and import Textual only now, because it is slow to import.

    Args:
        query: The search query.
        results: The closest chunks, nearest first.
    """
    from ostra.cli.search_browser import browse_results

    browse_results(query, results)


def _exit_index(message: str) -> NoReturn:
    """Print why ostra index cannot start and exit with status 2, as for any other invalid option."""
    print(f"ostra index: {message}", file=sys.stderr)
    raise SystemExit(2)


def _index_with_progress(
    config: AppConfig, session: IndexSession, sources: list[DocumentSource], reindex: bool = False
) -> None:
    """Embed and store the chunks of the sources, show the progress, then remove the documents that are gone.

    The run reports the changed files and ends with a summary. The removal runs only
    after every source was read without an error. The first Ctrl-C or SIGTERM stops the run after the current file,
    waiting at most STOP_TIMEOUT_SECONDS. A stopped run removes nothing, because the files it did not reach are
    still there.

    Args:
        config: The application settings.
        session: The open embedding model and its index.
        sources: The sources of the documents.
        reindex: Embed every chunk again, including the stored ones.

    Raises:
        SystemExit: With 128 plus the number of the signal, such as 143 for SIGTERM, after a stop.
    """
    with GracefulStop() as stop:
        with ProgressReporter(sources) as progress:
            _run_indexing(config, session, sources, reindex, progress, stop)
        if not stop.requested:
            _remove_missing_documents(session, sources, progress)
        print(progress.summary())

    if stop.requested:
        print(STOPPED_EARLY_MESSAGE)
        raise SystemExit(stop.exit_status)


def _run_indexing(
    config: AppConfig,
    session: IndexSession,
    sources: list[DocumentSource],
    reindex: bool,
    progress: ProgressReporter,
    stop: GracefulStop,
) -> None:
    """Index the sources with the settings, and report the progress.

    Args:
        config: The application settings.
        session: The open embedding model and its index.
        sources: The sources of the documents.
        reindex: Embed every chunk again, including the stored ones.
        progress: The reporter of the run.
        stop: Asked before each file whether a signal asked to stop.
    """
    run_indexing(
        chunk_size_tokens=config.chunk_size_tokens,
        chunk_overlap_tokens=config.chunk_overlap_tokens,
        collection=session.collection,
        embedding_model=session.embedding_model,
        sources=sources,
        reindex=reindex,
        on_document_started=progress.document_started,
        on_document_processed=progress.document_processed,
        chunking_strategy=config.chunking_strategy,
        should_stop=lambda: stop.requested,
    )


def _count(number: int, noun: str) -> str:
    """Write a count with its noun, plural when the count is not 1."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _require_folders(folders: list[Path], command: str) -> None:
    """Stop before any work when a given path is not an existing folder.

    Args:
        folders: The paths from the command line.
        command: The command that names the error, for example ostra config.

    Raises:
        SystemExit: With status 2, as for any other invalid option, naming the paths.
    """
    missing = [str(folder) for folder in folders if not folder.expanduser().is_dir()]
    if missing:
        print(f"{command}: not an existing folder: {', '.join(missing)}", file=sys.stderr)
        raise SystemExit(2)


def _check_index_paths(arguments: argparse.Namespace) -> None:
    """Stop ostra index before any work when its paths cannot be indexed.

    Args:
        arguments: The parsed index arguments.

    Raises:
        SystemExit: With status 2 when a given path does not exist, when a file has a type that ostra does not read,
            or when --all comes with paths.
    """
    if arguments.all and (arguments.paths or arguments.directory):
        _exit_index("--all cannot be combined with folders or files")

    _require_folders(arguments.directory or [], command="ostra index")
    paths = [path.expanduser() for path in arguments.paths]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        _exit_index(f"not an existing folder or file: {', '.join(missing)}")

    unsupported = [str(path) for path in paths if not (path.is_dir() or is_supported_file(path))]
    if unsupported:
        _exit_index(f"not a supported file ({', '.join(FILE_READERS)}): {', '.join(unsupported)}")


def _paths_to_index(arguments: argparse.Namespace) -> tuple[list[Path], list[Path]]:
    """Split the given paths into folders and files, or choose the current folder when none is given.

    The paths are absolute, so that the config file means the same paths in any working folder.

    Args:
        arguments: The parsed index arguments, with paths that exist.

    Returns:
        The folders and the single files to index.
    """
    given = [path.expanduser().resolve() for path in [*arguments.paths, *(arguments.directory or [])]]
    if not given:
        return [Path.cwd()], []

    return [path for path in given if path.is_dir()], [path for path in given if not path.is_dir()]


def _add_to_config(directories: list[Path], files: list[Path], config: AppConfig) -> None:
    """Add the folders and files to the config file when it does not list them yet, and tell the user.

    A file that a configured or given folder already offers is not added, because ostra index finds it there.

    Args:
        directories: The folders to index.
        files: The single files to index.
        config: The application settings.
    """
    config_path = default_config_path()
    for folder in directories:
        if add_directory(folder, config_path):
            print(f"Added the folder to the config file: {folder}")

    folders = FileSystemSource([*config.directories, *directories], recursive=config.recursive)
    for file in files:
        if not folders.covers(file) and add_file(file, config_path):
            print(f"Added the file to the config file: {file}")


def _indexed_document_id(collection: WritableCollection, file: Path) -> str:
    """Find the document ID under which a file is stored.

    The ID is the path as the index run saw it: ostra index resolves the links in a given path, but a folder of the
    config file can contain one. A file that was deleted after indexing can still be searched.

    Args:
        collection: The collection of the embedding model.
        file: The path from the command line.

    Returns:
        The document ID of the file.

    Raises:
        SystemExit: With status 1 and a message when the index has no chunks of the file.
    """
    path = file.expanduser()
    for candidate in (str(path.resolve()), os.path.abspath(path)):
        if collection.stored_digests(candidate):
            return candidate

    if path.is_dir():
        raise SystemExit(f"Error: {file} is a folder. ostra search takes a single file.")

    raise SystemExit(f"Error: {file} is not in the index. Run ostra index with this file first.")


def _apply_result(result: SetupResult, config_path: Path) -> None:
    """Index now when the user chose to, or remind the user to run ostra index when a change needs it."""
    if result.index_now:
        _index_after_save(result, config_path)
    elif result.index_changes and (result.config.directories or result.config.files):
        _print_index_reminder(result)


def _index_after_save(result: SetupResult, config_path: Path) -> None:
    """Index with the chosen settings. The settings of a model change are saved only after indexing."""
    if result.model_changed:
        _index_then_save(result, config_path)
    else:
        _index_saved_settings(config_path)


def _print_index_reminder(result: SetupResult) -> None:
    """Tell the user to run ostra index, and why searches may find nothing until then."""
    print(f"Run ostra index to apply the changes ({', '.join(result.index_changes)}).")
    if result.model_changed:
        print("Searches with the new model find nothing until then.")


def _index_then_save(result: SetupResult, config_path: Path) -> None:
    """Index with the new model, and save the settings only when indexing finished.

    A failure or Ctrl-C keeps the old settings in the file, so that the old model still matches the index.

    Args:
        result: The answers of the setup, with the new settings.
        config_path: The config file to write.
    """
    failure = _index_new_settings(result.config)
    if failure is None:
        save_config(result.config, config_path)
        print(f"Settings saved to {config_path}.")
        return

    _print_not_saved(result, failure)


def _print_not_saved(result: SetupResult, failure: BaseException) -> None:
    """Say why indexing stopped, that the settings were not saved, and what the user can do next.

    Without a config file, ostra used no settings before, so the message names no previous model.
    """
    keep = "Chunks embedded so far are kept; run ostra config again to save the settings and continue."
    still_used = f", so ostra still uses {result.previous_model}" if result.had_config_file else ""
    print(_stopped_text(failure))
    print(f"The settings were not saved{still_used}. {keep}")


def _index_new_settings(config: AppConfig) -> BaseException | None:
    """Index with the settings that are not saved yet, with the OSTRA_ environment variables applied.

    Returns:
        The error or Ctrl-C that stopped the indexing, or None when indexing finished.
    """
    try:
        settings = with_environment(config)
    except ValueError as error:
        return error

    return _index_settings(settings)


def _index_saved_settings(config_path: Path) -> None:
    """Index the configured folders with the saved settings, and report a failure without a traceback.

    The settings are read with load_config, so that the OSTRA_ environment variables apply as they do for
    ostra index and ostra search.

    Args:
        config_path: The saved config file.
    """
    try:
        config = load_config(config_path)
    except ValueError as error:
        print(_failure_message(error))
        return

    failure = _index_settings(config)
    if isinstance(failure, (KeyboardInterrupt, SystemExit)):
        print("Indexing stopped. The settings are saved; run ostra index to continue.")
    elif failure is not None:
        print(_failure_message(failure))


def _index_settings(config: AppConfig) -> BaseException | None:
    """Index the configured folders with these settings. Both index paths use it.

    A Ctrl-C or SIGTERM that stops the run after a file ends it with SystemExit, which counts as stopped here, so that
    the setup can say what happened to the settings.

    Returns:
        The error, Ctrl-C or signal that stopped the indexing, or None when indexing finished.
    """
    try:
        with open_index(config, create=True) as session:
            _index_with_progress(config, session, build_sources(config))
    except (KeyboardInterrupt, SystemExit, *_INDEX_ERRORS) as error:
        return error

    return None


def _stopped_text(failure: BaseException) -> str:
    """Name the error that stopped the indexing, or say that the user stopped it."""
    if isinstance(failure, (KeyboardInterrupt, SystemExit)):
        return "Indexing stopped."

    return f"Indexing stopped: {failure}"


def _failure_message(error: BaseException) -> str:
    """Say why indexing stopped and what the user can do about it."""
    if isinstance(error, (ConnectionError, httpx.HTTPError, ResponseError)):
        return f"Indexing stopped: {error}\nCheck the Ollama server, then run ostra index."

    return f"Indexing stopped: {error}\nFix the problem, then run ostra index."


def _remove_missing_documents(session: IndexSession, sources: list[DocumentSource], progress: ProgressReporter) -> None:
    """Remove the files that a complete run did not find.

    Args:
        session: The open embedding model and its index.
        sources: The sources of the documents.
        progress: The reporter of the run, with the IDs of the processed documents.
    """
    removed = remove_missing_documents(session.collection, sources, progress.processed_document_ids)
    if removed:
        print(f"Removed {_count(len(removed), 'file')} from the index (deleted, moved or no longer in the folders).")


def _should_browse(arguments: argparse.Namespace) -> bool:
    """Decide whether the search shows the chunks in the full-screen list, or prints them.

    --json always prints. --interactive and --no-interactive decide when given. Otherwise the list is shown when a
    person can answer it in a terminal and --full does not ask for the chunk texts.
    """
    if arguments.json:
        return False

    if arguments.interactive is not None:
        return bool(arguments.interactive)

    return not arguments.full and _is_terminal()


def _is_terminal() -> bool:
    """Check that a person can answer questions: both the input and the output are a terminal."""
    return sys.stdin.isatty() and sys.stdout.isatty()
