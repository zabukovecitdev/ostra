import argparse
from pathlib import Path

from ostra.cli.commands import run_config, run_index, run_search, run_status
from ostra.cli.config.menu import SETTING_SHORTCUTS
from ostra.embedding.embedding_model_registry import EMBEDDING_MODELS

DEFAULT_SEARCH_LIMIT = 5
"""Number of chunks that ostra search shows when --limit is not given."""


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser with the config, index, search and status commands.

    Returns:
        The parser. Each command has its own options. The --model and --database options work with index, search and
        status.
    """
    parser = argparse.ArgumentParser(
        prog="ostra",
        description="Index text files into a local vector database and search them.",
    )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--model",
        choices=list(EMBEDDING_MODELS),
        help="Embedding model to use. Overrides embedding_model in the config file.",
    )

    shared.add_argument(
        "--database",
        type=Path,
        metavar="PATH",
        help="Database path to use. The database file of the model goes next to it, named after the model. "
        "Overrides database_path in the config file.",
    )

    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    config = commands.add_parser(
        "config",
        aliases=["init"],
        help="Set up ostra, or change its settings.",
        description="Walk through the setup the first time, and change single settings later.",
    )
    config.set_defaults(handler=run_config, needs_index=False)
    config.add_argument(
        "setting",
        nargs="?",
        choices=list(SETTING_SHORTCUTS),
        help="Change only this setting: model, folders, chunks or database. Ignored when there is no config file "
        "with folders yet, because the setup then asks every question.",
    )
    config.add_argument(
        "--defaults",
        action="store_true",
        help="Ask no questions. Keep the current settings, or save the defaults when there is no config file.",
    )
    config.add_argument(
        "--directory",
        action="append",
        type=Path,
        metavar="PATH",
        help="Folder to add to the configured folders. Repeat the option for more folders.",
    )

    index = commands.add_parser(
        "index",
        parents=[shared],
        help="Embed and store the new or changed chunks of the current folder, or of the given folders and files.",
        description="Embed and store the new or changed chunks of the current folder, or of the given folders and "
        "files, and add them to the config file.",
    )
    index.set_defaults(handler=run_index, needs_index=True, create_index=True)
    index.add_argument(
        "paths",
        nargs="*",
        type=Path,
        metavar="PATH",
        help="Folders or single files to index and add to the config file, instead of the current folder.",
    )
    index.add_argument(
        "--directory",
        action="append",
        type=Path,
        metavar="PATH",
        help="Folder to index and add to the config file, instead of the current folder. Repeat the option for "
        "more folders.",
    )
    index.add_argument(
        "--all",
        action="store_true",
        help="Index every configured folder and file instead of the current folder, and remove the files that are no "
        "longer configured.",
    )
    index.add_argument(
        "--reindex",
        action="store_true",
        help="Embed every chunk again, including chunks that a previous run already stored.",
    )
    index.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        help="Index the files in the subfolders too, or not. Skip hidden subfolders, such as .git. "
        "Overrides recursive in the config file.",
    )

    search = commands.add_parser(
        "search",
        parents=[shared],
        help="Find the chunks closest to a query, in all files or in one file.",
        description="Find the chunks closest to a query, nearest first, in all files or in one file. In a terminal, "
        "list them with their files, show the text of the highlighted chunk, and open the file you pick. Otherwise "
        "print them.",
    )
    search.set_defaults(handler=run_search, needs_index=True, create_index=False)
    search.add_argument("query", help="The text to search for.")
    search.add_argument(
        "file",
        nargs="?",
        type=Path,
        metavar="FILE",
        help="Search only this indexed file, instead of every file.",
    )
    search.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SEARCH_LIMIT,
        help=f"Number of chunks to show. Default is {DEFAULT_SEARCH_LIMIT}.",
    )
    search.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        help="List the chunks with their files and open the one you pick, or print the chunks. By default the list "
        "is shown when the command runs in a terminal without --json or --full.",
    )
    search.add_argument(
        "--max-distance",
        type=float,
        metavar="DISTANCE",
        help="Hide chunks with a larger cosine distance. Distance runs from 0 (same direction) to 2 (opposite).",
    )
    search.add_argument(
        "--binary-search",
        action=argparse.BooleanOptionalAction,
        help="Take 20 candidates by the binary quantized vectors, then rerank them by the full vectors. "
        "--no-binary-search compares the query with every full vector. By default the binary_search setting applies.",
    )
    search.add_argument(
        "--full",
        action="store_true",
        help="Print the whole text of each chunk. By default the text is shortened.",
    )
    search.add_argument(
        "--json",
        action="store_true",
        help="Print the chunks as a JSON list, with the full text.",
    )

    status = commands.add_parser(
        "status",
        parents=[shared],
        help="Show the folders, the index, its size and the Ollama connection.",
        description="Show the config file, the folders, the indexed files and chunks of each model, the size of the "
        "database and whether the Ollama server answers. Changes nothing.",
    )
    status.set_defaults(handler=run_status, needs_index=False)
    status.add_argument("--json", action="store_true", help="Print the overview as JSON, for scripts.")

    return parser
