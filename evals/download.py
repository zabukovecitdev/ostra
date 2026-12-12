"""Download the datasets that are too large to commit, and convert them to the layout of a dataset folder.

A downloaded dataset is built from files pinned to one revision and checked against their SHA-256, so that it is
the same on every machine and its fingerprint stays the same. Its folder is in .gitignore.

Run `make datasets` to download them ahead of time. A run downloads its dataset on its own when it is missing.
"""

import argparse
import hashlib
import html
import json
import re
import shutil
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from evals.dataset import DATA_DIRECTORY, DATASET_FILE, TASKS_FILE

DATASETS_DIRECTORY = Path(__file__).parent / "datasets"
"""The folder that holds the datasets."""
DOWNLOAD_TIMEOUT_SECONDS = 120
"""How long the download of one file may take."""
MULTIHOP_RAG_URL = (
    "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
)
"""The MultiHop-RAG files on Hugging Face, pinned to one commit."""
MULTIHOP_RAG_CORPUS = ("corpus.json", "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f")
"""The file of the 609 news articles, and its SHA-256."""
MULTIHOP_RAG_QUERIES = ("MultiHopRAG.json", "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff")
"""The file of the 2,556 questions, and its SHA-256."""
FILE_NAME_LENGTH = 80
"""The longest name of a document file, without the extension."""

Fetch = Callable[[str], bytes]
"""Downloads the bytes at a URL. Tests pass one that returns fixed bytes."""


@dataclass(frozen=True)
class Download:
    """Describe a dataset that is downloaded instead of committed.

    Attributes:
        name: The folder name of the dataset in evals/datasets.
        source: Where the data comes from, printed before the download and written to dataset.json.
        language: The language of the documents and the questions, such as en, written to dataset.json.
        build: Downloads the data and writes tasks.json and data/ into the folder it gets.
    """

    name: str
    source: str
    language: str
    build: Callable[[Path, Fetch], None]


def ensure_dataset(dataset_directory: Path, fetch: Fetch | None = None) -> bool:
    """Download a dataset when it can be downloaded and is not there yet.

    The dataset is built in a temporary folder next to it and renamed when it is complete, so that a broken
    download never looks like a dataset.

    Args:
        dataset_directory: The dataset folder.
        fetch: Downloads the bytes at a URL. None downloads them with httpx.

    Returns:
        Whether the dataset was downloaded now.

    Raises:
        ValueError: When the folder exists without a tasks.json, or a downloaded file has another hash.
        httpx.HTTPError: When a download fails.
    """
    download = DOWNLOADS.get(dataset_directory.name)
    if download is None or (dataset_directory / TASKS_FILE).is_file():
        return False

    if dataset_directory.exists():
        raise ValueError(
            f"Dataset folder has no {TASKS_FILE}. Delete it to download it again. Dataset={dataset_directory}"
        )

    print(f"Downloading dataset {download.name} from {download.source}", flush=True)
    partial = dataset_directory.with_name(f".{dataset_directory.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    download.build(partial, fetch or fetch_url)
    description = {"source": download.source, "language": download.language}
    (partial / DATASET_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    partial.rename(dataset_directory)
    return True


def fetch_url(url: str) -> bytes:
    """Download the bytes at a URL, following redirects.

    Args:
        url: The address of the file.

    Returns:
        The bytes of the file.

    Raises:
        httpx.HTTPError: When the server does not answer or answers with an error.
    """
    response = httpx.get(url, follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.content


def main(argv: list[str] | None = None) -> None:
    """Download the datasets named on the command line, or every downloadable dataset that is missing.

    Args:
        argv: Command line arguments without the program name. Read sys.argv when None.
    """
    parser = argparse.ArgumentParser(prog="evals.download", description="Download the eval datasets.")
    parser.add_argument("names", nargs="*", help=f"Datasets to download: {', '.join(DOWNLOADS)}. Default: all.")
    arguments = parser.parse_args(argv)
    unknown = [name for name in arguments.names if name not in DOWNLOADS]
    if unknown:
        parser.error(f"Not a downloadable dataset: {', '.join(unknown)}. Choose from: {', '.join(DOWNLOADS)}")

    for name in arguments.names or DOWNLOADS:
        try:
            downloaded = ensure_dataset(DATASETS_DIRECTORY / name)
        except (httpx.HTTPError, ValueError) as error:
            sys.exit(str(error))

        print(f"{name}: {'downloaded' if downloaded else 'already there'}")


@dataclass(frozen=True)
class _Article:
    """Hold one news article of MultiHop-RAG.

    Attributes:
        title: The headline of the article.
        source: The publication, such as The Verge.
        published_at: The publication time as an ISO 8601 text.
        url: The address of the article, which the questions cite as evidence.
        body: The text of the article.
    """

    title: str
    source: str
    published_at: str
    url: str
    body: str


@dataclass(frozen=True)
class _Question:
    """Hold one question of MultiHop-RAG.

    Attributes:
        question: The text of the question.
        answer: The expected answer.
        kind: The question type without its _query suffix: inference, comparison, temporal or null.
        evidence_urls: The URLs of the articles that answer the question. Empty for a null question.
    """

    question: str
    answer: str
    kind: str
    evidence_urls: list[str]


def _build_multihop_rag(directory: Path, fetch: Fetch) -> None:
    """Build the multihop-rag-v1 dataset: one text file per article and the questions that have an answer.

    Each article file starts with the title, the source and the date, because many questions name them, such as
    "as reported by The Verge". The null questions, which no article answers, are left out. Each question keeps its
    type as its group, and lists all the articles that answer it as expected.

    Args:
        directory: The empty folder to write the dataset into.
        fetch: Downloads the bytes at a URL.
    """
    articles = [_parse_article(entry) for entry in _download_json(fetch, MULTIHOP_RAG_CORPUS)]
    questions = [_parse_question(entry) for entry in _download_json(fetch, MULTIHOP_RAG_QUERIES)]
    file_names = _write_articles(directory / DATA_DIRECTORY, articles)
    tasks = [
        {
            "id": number,
            "question": question.question,
            "expected": list(dict.fromkeys(file_names[url] for url in question.evidence_urls)),
            "answer": question.answer,
            "group": question.kind,
        }
        for number, question in enumerate(questions, 1)
        if question.evidence_urls
    ]
    text = json.dumps(tasks, indent=2, ensure_ascii=False) + "\n"
    (directory / TASKS_FILE).write_text(text, encoding="utf-8")


def _download_json(fetch: Fetch, file: tuple[str, str]) -> list:
    """Download one MultiHop-RAG file, check its SHA-256 and parse it.

    Args:
        fetch: Downloads the bytes at a URL.
        file: The file name and its expected SHA-256.

    Returns:
        The parsed JSON list.

    Raises:
        ValueError: When the file has another hash than the pinned one.
    """
    name, expected_hash = file
    data = fetch(f"{MULTIHOP_RAG_URL}/{name}")
    actual_hash = hashlib.sha256(data).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(f"Downloaded file has another SHA-256. File={name} Expected={expected_hash} Got={actual_hash}")

    return json.loads(data)


def _parse_article(entry: object) -> _Article:
    """Read one article of corpus.json, with HTML entities such as &#039; in the title turned into characters."""
    if not isinstance(entry, dict):
        raise ValueError(f"Expected a JSON object. Got={type(entry).__name__}")

    return _Article(
        title=html.unescape(entry["title"]),
        source=entry["source"],
        published_at=entry["published_at"],
        url=entry["url"],
        body=entry["body"],
    )


def _parse_question(entry: object) -> _Question:
    """Read one question of MultiHopRAG.json. Line breaks and repeated spaces in the question become one space."""
    if not isinstance(entry, dict):
        raise ValueError(f"Expected a JSON object. Got={type(entry).__name__}")

    return _Question(
        question=" ".join(entry["query"].split()),
        answer=entry["answer"],
        kind=entry["question_type"].removesuffix("_query"),
        evidence_urls=[evidence["url"] for evidence in entry["evidence_list"]],
    )


def _write_articles(directory: Path, articles: list[_Article]) -> dict[str, str]:
    """Write each article to a text file named after its title.

    Args:
        directory: The data folder to write into.
        articles: The articles.

    Returns:
        The file name of each article, by its URL.
    """
    directory.mkdir()
    file_names: dict[str, str] = {}
    taken: set[str] = set()
    for article in articles:
        name = _file_name(article.title, taken)
        taken.add(name)
        file_names[article.url] = name
        text = f"{article.title}\n{article.source}, {article.published_at}\n\n{article.body}\n"
        (directory / name).write_text(text, encoding="utf-8")

    return file_names


def _file_name(title: str, taken: set[str]) -> str:
    """Turn a title into a file name of lowercase ASCII words joined by hyphens, with a number when it is taken."""
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")[:FILE_NAME_LENGTH].rstrip("-") or "article"
    name, number = f"{stem}.txt", 2
    while name in taken:
        name, number = f"{stem}-{number}.txt", number + 1

    return name


DOWNLOADS = {
    download.name: download
    for download in (
        Download(
            name="multihop-rag-v1",
            source="MultiHop-RAG (Tang and Yang, 2024), ODC-BY, huggingface.co/datasets/yixuantt/MultiHopRAG",
            language="en",
            build=_build_multihop_rag,
        ),
    )
}
"""The datasets that are downloaded instead of committed, by folder name."""


if __name__ == "__main__":
    main()
