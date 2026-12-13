from collections.abc import Iterable
from dataclasses import dataclass

from ostra.services.ingestion.splitter import Splitter


class SplitterRegistry:
    """Look up the splitter of a file extension among splitters that were built once, at startup.

    The splitters already hold their chunk size, overlap and tokenizer, so the lookup needs the extension only.
    """

    def __init__(self, default: Splitter, routes: Iterable[ExtensionSplitter] = ()) -> None:
        """Keep the splitters to look up.

        Args:
            default: The splitter of every extension that no route names, and of a document without one.
            routes: The splitter of each group of extensions. A later route wins over an earlier one.
        """
        self._default = default
        self._by_extension = {extension.lower(): route.splitter for route in routes for extension in route.extensions}

    def get(self, extension: str) -> Splitter:
        """Return the splitter for a file extension.

        Args:
            extension: The file extension with its dot, such as .md, in any letter case. An empty string means none.

        Returns:
            The splitter of the extension, or the default splitter.
        """
        return self._by_extension.get(extension.lower(), self._default)


@dataclass(frozen=True)
class ExtensionSplitter:
    """Name the splitter of the files with some extensions.

    Attributes:
        extensions: The file extensions with their dot, such as .md. The letter case does not matter.
        splitter: The splitter of those files.
    """

    extensions: tuple[str, ...]
    splitter: Splitter
