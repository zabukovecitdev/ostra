import json
from dataclasses import asdict

from ostra.embedding.providers.ollama_embedding_provider import pull_command
from ostra.index.collection_statistics import CollectionStatistics
from ostra.status.status_service import AppStatus, FolderCoverage, IndexStatus, OllamaConnection, PathStatus

LABEL_WIDTH = 12
"""The width of the section labels, so that the values line up."""
INDENT = " " * LABEL_WIDTH
"""The indent of the lines under a section label."""
SIZE_UNITS = ("B", "KB", "MB", "GB", "TB")
"""The units of a file size, each 1024 times the one before."""


def print_status(status: AppStatus, as_json: bool) -> None:
    """Print the overview of the settings, the index and the Ollama connection.

    Args:
        status: The overview.
        as_json: Print the overview as JSON for scripts instead of aligned text.
    """
    if as_json:
        print(json.dumps(asdict(status), indent=2, default=str))
        return

    print("\n\n".join(_sections(status)))


def format_size(size: int) -> str:
    """Write a file size with the largest unit that keeps the number at 1 or more.

    The unit is chosen after rounding, so that a size just below 1 MB reads "1.0 MB", not "1024.0 KB".

    Args:
        size: The size in bytes.

    Returns:
        The size, such as "512 B" or "12.4 MB".
    """
    value = float(size)
    for unit in SIZE_UNITS[:-1]:
        if unit == "B" and value < 1024:
            return f"{value:.0f} {unit}"
        if round(value, 1) < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024

    return f"{value:.1f} {SIZE_UNITS[-1]}"


def _line(label: str, value: str) -> str:
    """Write a section label and its value, with the value at the label width."""
    return f"{label:<{LABEL_WIDTH}}{value}"


def _count(count: int, noun: str) -> str:
    """Write a number with its noun, such as "1 file" or "1,250 files"."""
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


def _path_lines(paths: list[PathStatus]) -> list[str]:
    """Write one indented line for each folder or file, marking the missing ones."""
    return [f"{INDENT}{path.path}{'' if path.exists else ' (not found)'}" for path in paths]


def _sections(status: AppStatus) -> list[str]:
    """Return the text of each section: settings, folders, index and Ollama."""
    model_line = f"{status.embedding_model} ({_where_model_runs(status.ollama)})"
    config_note = "" if status.config_exists else " (not created yet, the defaults apply)"
    settings = [_line("Config", f"{status.config_path}{config_note}"), _line("Model", model_line)]
    return [
        "\n".join(settings),
        "\n".join([*_folder_lines(status), *_file_lines(status)]),
        "\n".join([*_index_lines(status.index, status.embedding_model), *_coverage_lines(status.coverage)]),
        "\n".join(_ollama_lines(status.ollama, status.embedding_model)),
    ]


def _where_model_runs(ollama: OllamaConnection) -> str:
    """Say where the model runs: on Ollama, or in the ostra process."""
    return "runs on Ollama" if ollama.model is not None else "runs in ostra on the CPU"


def _folder_lines(status: AppStatus) -> list[str]:
    """Write the number of folders, the subfolder setting and each folder, marking the missing ones."""
    if not status.folders:
        return [_line("Folders", "none configured. Add folders with ostra config.")]

    subfolders = "subfolders included" if status.recursive else "top level only"
    count = len(status.folders)
    header = _line("Folders", f"{count} configured, {subfolders}")
    return [header, *_path_lines(status.folders)]


def _file_lines(status: AppStatus) -> list[str]:
    """Write the number of single files and each file, marking the missing ones, or nothing without files."""
    if not status.files:
        return []

    return [_line("Files", f"{len(status.files)} configured"), *_path_lines(status.files)]


def _index_lines(index: IndexStatus, current_model: str) -> list[str]:
    """Write the folder of the model databases and their size, then one line for each collection, the current model
    first.

    An empty index of another model is left out.
    """
    folder = index.database_path.parent
    if index.database_bytes is None:
        return [_line("Index", f"{folder}"), f"{INDENT}Not created yet. Run ostra index to create it."]

    header = _line("Index", f"{folder}, {format_size(index.database_bytes)}")
    if index.error is not None:
        return [header, f"{INDENT}Could not be read: {index.error}"]

    shown = [statistics for statistics in index.indexes if statistics.chunks or statistics.model_id == current_model]
    shown.sort(key=lambda statistics: statistics.model_id != current_model)
    lines = [header, *_collection_lines(shown, current_model)]
    if current_model not in {statistics.model_id for statistics in shown}:
        lines.append(f"{INDENT}No index for {current_model} yet. Run ostra index to create it.")

    return lines


def _coverage_lines(coverage: FolderCoverage | None) -> list[str]:
    """Say how many files in the folders the index of the current model holds, and what ostra index would change.

    Args:
        coverage: The comparison of the folders with the index, or None when there is none.

    Returns:
        The lines, or none when there is nothing to compare.
    """
    if coverage is None or not (coverage.files_in_folders or coverage.gone):
        return []

    lines = [f"{INDENT}Indexed {coverage.indexed:,} of {_count(coverage.files_in_folders, 'file')} in the folders."]
    if coverage.not_indexed:
        not_indexed = _count(coverage.not_indexed, "file")
        lines.append(f"{INDENT}{not_indexed} not indexed yet (new, or skipped such as scanned PDFs). Run ostra index.")
    if coverage.gone:
        pronoun = "it" if coverage.gone == 1 else "them"
        gone = _count(coverage.gone, "file")
        lines.append(f"{INDENT}{gone} no longer in the folders. Run ostra index to remove {pronoun}.")

    return lines


def _collection_lines(indexes: list[CollectionStatistics], current_model: str) -> list[str]:
    """Write one aligned line for each collection, and mark the index of the current model."""
    width = max((len(statistics.model_id) for statistics in indexes), default=0)
    lines = []
    for statistics in indexes:
        files = f"{_count(statistics.files, 'file'):>13}"
        chunks = f"{_count(statistics.chunks, 'chunk'):>16}"
        when = f"last indexed {_format_time(statistics.last_indexed)}" if statistics.last_indexed else "empty"
        mark = "  (current)" if statistics.model_id == current_model else ""
        lines.append(f"{INDENT}{statistics.model_id:<{width}} {files} {chunks}   {when}{mark}")

    return lines


def _format_time(stored: str) -> str:
    """Shorten a stored UTC time such as "2026-11-30 13:05:12" to "2026-11-30 13:05 UTC"."""
    return f"{stored[:16]} UTC"


def _ollama_lines(ollama: OllamaConnection, current_model: str) -> list[str]:
    """Write the Ollama address and whether the server answers and has the model."""
    header = _line("Ollama", ollama.base_url)
    if ollama.status is None or ollama.model is None:
        return [header, f"{INDENT}Not checked: {current_model} does not need Ollama."]

    if not ollama.status.reachable:
        hint = f"Not reachable. {current_model} needs this server. Start Ollama, or check the address."
        return [header, f"{INDENT}{hint}"]

    if not ollama.status.model_present:
        command = pull_command(ollama.model)
        return [header, f"{INDENT}Connected, but the server does not have {current_model}. Run: {command}"]

    return [header, f"{INDENT}Connected, has {current_model}"]
