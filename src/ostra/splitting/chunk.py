from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """One piece of a document that the pipeline embeds, with where it sits in the document.

    Attributes:
        text: The text of the chunk, as it is embedded.
        heading_path: The headings that the chunk sits under, from the top level down, such as
            ("Install", "Linux"). Empty when the splitter does not know the document's headings.
    """

    text: str
    heading_path: tuple[str, ...] = ()
