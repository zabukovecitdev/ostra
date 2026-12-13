import pytest

from ostra.services.ingestion.splitter import Splitter
from ostra.services.ingestion.splitter_registry import ExtensionSplitter, SplitterRegistry
from ostra.services.ingestion.text_splitter import TextSplitter


def make_splitter() -> TextSplitter:
    """Build a word splitter that counts characters as tokens."""
    return TextSplitter(10, 2, count_tokens=len)


@pytest.mark.parametrize("extension", [".md", ".MD"])
def test_get__registered_extension__returns_its_splitter(extension: str) -> None:
    """Return the splitter of a registered extension, whatever the letter case."""
    markdown = make_splitter()
    registry = SplitterRegistry(default=make_splitter(), routes=[ExtensionSplitter((".Md",), markdown)])

    assert registry.get(extension) is markdown


@pytest.mark.parametrize("extension", [".txt", ""])
def test_get__other_extension__returns_the_default_splitter(extension: str) -> None:
    """Return the default splitter for an extension that is not registered and for a document without one."""
    default = make_splitter()
    registry = SplitterRegistry(default=default, routes=[ExtensionSplitter((".md",), make_splitter())])

    assert registry.get(extension) is default


def test_splitter__subclass_without_split_text__cannot_be_created() -> None:
    """Make every splitter implement split_text, so that a missing one fails when it is built, not when it is used."""

    class Incomplete(Splitter):
        pass

    with pytest.raises(TypeError, match="split_text"):
        Incomplete()
