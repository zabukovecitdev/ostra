import json
from dataclasses import dataclass

from ostra.search.search_result import SearchResult

MAX_SHORT_TEXT_CHARACTERS = 300
"""Characters of a chunk that a search result shows before it cuts the text with an ellipsis."""


def similarity(distance: float) -> float:
    """Convert a cosine distance to a similarity.

    Args:
        distance: The cosine distance of a chunk. 0 means the same direction and 1 means unrelated.

    Returns:
        The similarity from -1 to 1, where 1 means the same direction.
    """
    return 1 - distance


@dataclass(frozen=True)
class SearchOutputOptions:
    """Hold how the search results are printed.

    Attributes:
        full_text: Print the whole text of each chunk instead of its first characters.
        as_json: Print the results as JSON instead of text.
    """

    full_text: bool = False
    as_json: bool = False


def shorten_text(text: str, full_text: bool) -> str:
    """Cut a chunk text to a short preview, unless the full text is requested.

    Args:
        text: The text of the chunk.
        full_text: Return the text unchanged when True.

    Returns:
        The text, or its first characters followed by an ellipsis when it is long.
    """
    if full_text or len(text) <= MAX_SHORT_TEXT_CHARACTERS:
        return text

    return text[:MAX_SHORT_TEXT_CHARACTERS].rstrip() + "..."


def print_search_results(results: list[SearchResult], options: SearchOutputOptions) -> None:
    """Print the chunks of a search, nearest first. The other files with the same text follow the first file.

    Args:
        results: The chunks to print.
        options: Print the whole text of each chunk instead of a shortened text, and print JSON instead of text.
    """
    if options.as_json:
        print(json.dumps([_result_to_dict(result) for result in results], ensure_ascii=False, indent=2))
        return

    if not results:
        print("No matching chunks.")
        return

    for result in results:
        print(f"match {round(similarity(result.distance) * 100)}%  file={result.document.document_id}")
        for document in result.other_documents:
            print(f"  also in file={document.document_id}")
        print(shorten_text(result.text, options.full_text))
        print()


def _result_to_dict(result: SearchResult) -> dict:
    """Convert a search result to a dictionary that holds the full text.

    Args:
        result: The result of the search.

    Returns:
        The document ID, source and title of the first document, the paths of the other files with the same text, and
        the distance, similarity and full text of the chunk.
    """
    document = result.document
    return {
        "document_id": document.document_id,
        "source": document.source,
        "title": document.title,
        "file_path": document.document_id,
        "also_in": [other.document_id for other in result.other_documents],
        "distance": result.distance,
        "similarity": round(similarity(result.distance), 4),
        "text": result.text,
    }
