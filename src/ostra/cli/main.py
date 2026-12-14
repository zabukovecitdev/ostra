from ostra.cli.commands import apply_database_override
from ostra.cli.logging_setup import configure_logging
from ostra.cli.parser import build_parser
from ostra.config.config_repository import load_config
from ostra.embedding.providers.model_download_error import ModelDownloadError
from ostra.embedding.providers.ollama_model_missing_error import OllamaModelMissingError
from ostra.embedding.providers.ollama_unavailable_error import OllamaUnavailableError
from ostra.index.model_not_indexed_error import ModelNotIndexedError
from ostra.index_session import open_index


def main(argv: list[str] | None = None) -> None:
    """Run the command given on the command line, or print the help when no command is given.

    An Ollama server that does not answer, or that does not have the model, ends the command with a message that names
    its address, not a traceback. So does a FastEmbed model that cannot be downloaded, and a search with a model that
    has no index yet.

    Args:
        argv: Command line arguments without the program name. Read sys.argv when None.

    Raises:
        SystemExit: With status 1 and the message, when the Ollama server of the model does not answer or does not
            have the model, when the FastEmbed model cannot be downloaded, or when the model has no index to search.
    """
    configure_logging()
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return

    if not arguments.needs_index:
        arguments.handler(arguments)
        return

    config = apply_database_override(load_config(), arguments.database)
    try:
        with open_index(config, model_id=arguments.model, create=arguments.create_index) as session:
            arguments.handler(arguments, config, session)
    except (OllamaUnavailableError, OllamaModelMissingError, ModelDownloadError, ModelNotIndexedError) as error:
        raise SystemExit(f"Error: {error}") from None


if __name__ == "__main__":
    main()
