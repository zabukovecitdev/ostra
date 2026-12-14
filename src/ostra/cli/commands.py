import argparse
import sqlite3
import sys
from pathlib import Path

import httpx
from ollama import ResponseError

from ostra.cli.graceful_stop import GracefulStop
from ostra.cli.init.prompter import DefaultsPrompter, Prompter, SetupCancelled
from ostra.cli.init.wizard import SetupResult, run_setup
from ostra.cli.progress import ProgressReporter
from ostra.cli.search_output import SearchOutputOptions, print_search_results
from ostra.cli.status_output import print_status
from ostra.config.app_config import AppConfig
from ostra.config.config_repository import add_directory, default_config_path, load_config
from ostra.config.constants import NO_DIRECTORIES_MESSAGE, STOPPED_EARLY_MESSAGE
from ostra.documents.document_source import DocumentSource
from ostra.documents.selected_documents_source import SelectedDocumentsSource
from ostra.documents.source_factory import build_sources
from ostra.index.chunk_match import ChunkMatch
from ostra.index_session import IndexSession, open_index
from ostra.indexing.document_cleanup import remove_missing_documents
from ostra.indexing.indexing_service import build_detector, run_indexing
from ostra.indexing.near_duplicate_detector import NearDuplicateDetector
from ostra.search.chunk_search_service import ChunkSearchService
from ostra.status.status_service import collect_status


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
    """Embed and store the new or changed chunks of the given folders, or else of the current folder.

    With --all, index every configured folder and remove the files of the folders that are no longer configured.

    Args:
        arguments: The parsed index arguments.
        config: The application settings.
        session: The open embedding model and its index.

    Raises:
        SystemExit: With status 2 when a given path is not a folder, or when --all comes with folders.
    """
    print("Database ready.")
    directories = _directories_to_index(arguments)
    if directories is None and not config.directories:
        print(NO_DIRECTORIES_MESSAGE)
        return

    sources = build_sources(config, directories=directories, recursive=arguments.recursive)
    _index_with_progress(config, session, sources, reindex=arguments.reindex)


def run_init(arguments: argparse.Namespace) -> None:
    """Ask the setup questions, save the settings and index the folders when a change needs it.

    Args:
        arguments: The parsed init arguments.

    Raises:
        SystemExit: When the questions cannot be asked, because the input is not a terminal; with status 2 when a
            --directory path is not a folder; with status 1 when --defaults cannot save the settings.
    """
    if not (arguments.defaults or sys.stdin.isatty()):
        raise SystemExit("ostra init needs a terminal. Use ostra init --defaults, or edit the config file.")

    given = arguments.directory or []
    _require_folders(given, command="ostra init")
    prompter: Prompter = DefaultsPrompter() if arguments.defaults else questionary_prompter()
    config_path = default_config_path()
    result = run_setup(prompter, config_path, directories=given)
    if result is None and arguments.defaults:
        raise SystemExit(1)

    if result is None or not (result.index_changes and result.config.directories):
        return

    if arguments.defaults or not _confirm_index(prompter):
        _print_index_reminder(result)
        return

    _index_saved_settings(config_path)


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
    """
    binary_search = config.binary_search if arguments.binary_search is None else arguments.binary_search
    service = ChunkSearchService(
        embedding_provider=session.embedding_model.provider,
        model_index=session.model_index,
        binary_search=binary_search,
    )
    matches = service.search(query=arguments.query, limit=arguments.limit, max_distance=arguments.max_distance)
    if _should_browse(arguments):
        browse(arguments.query, matches)
        return

    print_search_results(matches, SearchOutputOptions(full_text=arguments.full, as_json=arguments.json))


def questionary_prompter() -> Prompter:
    """Return the prompter that asks in the terminal, and import questionary only now, because it is slow to import.

    Returns:
        The questionary prompter.
    """
    from ostra.cli.init.questionary_prompter import QuestionaryPrompter

    return QuestionaryPrompter()


def browse(query: str, matches: list[ChunkMatch]) -> None:
    """Show the chunks in the full-screen list, and import Textual only now, because it is slow to import.

    Args:
        query: The search query.
        matches: The closest chunks, nearest first.
    """
    from ostra.cli.search_browser import browse_results

    browse_results(query, matches)


def _index_with_progress(
    config: AppConfig, session: IndexSession, sources: list[DocumentSource], reindex: bool = False
) -> None:
    """Embed and store the chunks of the sources, show the progress, then remove the documents that are gone.

    The run reports the changed files and the near-duplicate chunks, and ends with a summary. The removal runs only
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
    detection = config.near_duplicate_detection
    detector = build_detector(session.model_index, config.near_duplicate_threshold) if detection else None
    with GracefulStop() as stop:
        with ProgressReporter(sources) as progress:
            _run_indexing(config, session, sources, reindex, progress, detector, stop)
        if not stop.requested:
            _remove_missing_documents(config, session, sources, progress, detector, stop)
        print(progress.summary())
        if detection:
            print(progress.near_duplicate_summary())

    if stop.requested:
        print(STOPPED_EARLY_MESSAGE)
        raise SystemExit(stop.exit_status)


def _run_indexing(
    config: AppConfig,
    session: IndexSession,
    sources: list[DocumentSource],
    reindex: bool,
    progress: ProgressReporter,
    detector: NearDuplicateDetector | None,
    stop: GracefulStop,
) -> None:
    """Index the sources with the settings, and report the progress and the near-duplicate chunks.

    Args:
        config: The application settings.
        session: The open embedding model and its index.
        sources: The sources of the documents.
        reindex: Embed every chunk again, including the stored ones.
        progress: The reporter of the run.
        detector: The near-duplicate detector, or None when the detection is off.
        stop: Asked before each file whether a signal asked to stop.
    """
    run_indexing(
        chunk_size_tokens=config.chunk_size_tokens,
        chunk_overlap_tokens=config.chunk_overlap_tokens,
        model_index=session.model_index,
        embedding_model=session.embedding_model,
        sources=sources,
        reindex=reindex,
        on_document_started=progress.document_started,
        on_document_processed=progress.document_processed,
        detector=detector,
        on_near_duplicate=progress.near_duplicate_detected,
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
        command: The command that names the error, for example ostra init.

    Raises:
        SystemExit: With status 2, as for any other invalid option, naming the paths.
    """
    missing = [str(folder) for folder in folders if not folder.expanduser().is_dir()]
    if missing:
        print(f"{command}: not an existing folder: {', '.join(missing)}", file=sys.stderr)
        raise SystemExit(2)


def _directories_to_index(arguments: argparse.Namespace) -> list[Path] | None:
    """Choose the folders of ostra index, and add the chosen folders to the config file.

    The folders are saved as absolute paths, so that the config file means the same folders in any working folder.

    Args:
        arguments: The parsed index arguments.

    Returns:
        None with --all, which means every configured folder. Otherwise the given folders, or the current folder.

    Raises:
        SystemExit: With status 2 when a given path is not a folder, or when --all comes with folders.
    """
    given = [*arguments.folders, *(arguments.directory or [])]
    if arguments.all and given:
        print("ostra index: --all cannot be combined with folders", file=sys.stderr)
        raise SystemExit(2)

    if arguments.all:
        return None

    _require_folders(given, command="ostra index")
    directories = [path.expanduser().resolve() for path in given] or [Path.cwd()]
    for folder in directories:
        _add_to_config(folder)

    return directories


def _add_to_config(folder: Path) -> None:
    """Add the folder to the config file when the file does not list it yet, and tell the user."""
    if add_directory(folder, default_config_path()):
        print(f"Added the folder to the config file: {folder}")


def _confirm_index(prompter: Prompter) -> bool:
    """Ask whether to index now. Ctrl-C counts as no, because the settings are already saved."""
    try:
        return prompter.confirm("Index now to apply the changes?", default=True)
    except SetupCancelled:
        return False


def _print_index_reminder(result: SetupResult) -> None:
    """Tell the user to run ostra index, and why searches may find nothing until then."""
    print(f"Run ostra index to apply the changes ({', '.join(result.index_changes)}).")
    if result.model_changed:
        print("Searches with the new model find nothing until then.")


def _index_saved_settings(config_path: Path) -> None:
    """Index the configured folders with the saved settings, and report a failure without a traceback.

    The settings are read with load_config, so that the OSTRA_ environment variables apply as they do for
    ostra index and ostra search.

    Args:
        config_path: The saved config file.
    """
    try:
        config = load_config(config_path)
        with open_index(config, create=True) as session:
            _index_with_progress(config, session, build_sources(config))
    except (ConnectionError, httpx.HTTPError, ResponseError) as error:
        print(f"Indexing stopped: {error}\nCheck the Ollama server, then run ostra index.")
    except (ValueError, sqlite3.Error) as error:
        print(f"Indexing stopped: {error}\nFix the problem, then run ostra index.")


def _remove_missing_documents(
    config: AppConfig,
    session: IndexSession,
    sources: list[DocumentSource],
    progress: ProgressReporter,
    detector: NearDuplicateDetector | None,
    stop: GracefulStop,
) -> None:
    """Remove the files that a complete run did not find, then index again the files that matched them.

    Args:
        config: The application settings.
        session: The open embedding model and its index.
        sources: The sources of the documents.
        progress: The reporter of the run, with the IDs of the processed documents.
        detector: The near-duplicate detector, or None when the detection is off.
        stop: Asked before each file that is indexed again whether a signal asked to stop.
    """
    removed = remove_missing_documents(session.model_index, sources, progress.processed_document_ids)
    if not removed:
        return

    print(f"Removed {_count(len(removed), 'file')} from the index (deleted, moved or no longer in the folders).")
    _index_again_after_removal(config, session, sources, progress, detector, set(removed), stop)


def _index_again_after_removal(
    config: AppConfig,
    session: IndexSession,
    sources: list[DocumentSource],
    progress: ProgressReporter,
    detector: NearDuplicateDetector | None,
    removed: set[str],
    stop: GracefulStop,
) -> None:
    """Index again the documents whose skipped chunks matched a removed document, so that they are stored now.

    A moved file matches the chunks of its old path in the run, and the old path is removed only after the run.
    Without this step, the moved file would be stored only on the next run.

    Args:
        config: The application settings.
        session: The open embedding model and its index.
        sources: The sources of the documents.
        progress: The reporter of the run.
        detector: The near-duplicate detector, or None when the detection is off.
        removed: The IDs of the removed documents.
        stop: Asked before each file whether a signal asked to stop.
    """
    again = progress.documents_matching(removed)
    if detector is None or not again:
        return

    for document_id in removed:
        detector.retain(document_id, set())
    progress.forget_near_duplicates(again)
    print(f"Indexing {_count(len(again), 'file')} again, because the chunks that they matched were removed.")
    selected: list[DocumentSource] = [SelectedDocumentsSource(source, again) for source in sources]
    _run_indexing(config, session, selected, False, progress, detector, stop)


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
