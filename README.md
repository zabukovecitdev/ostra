<div align="center">

# ostra

**Private semantic search for your own text files.**

[![CI](https://github.com/zabukovecitdev/ostra/actions/workflows/ci.yml/badge.svg)](https://github.com/zabukovecitdev/ostra/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/types-mypy-2a6db2)](https://mypy-lang.org)

*The Greek word ὄστρακον (ostrakon) means "shell" or "potsherd". Athenians used ostraka, pottery fragments, to vote in ostracism. The word also gave us "ostracize".*

</div>

---

ostra is a local retrieval pipeline for personal text files. It splits each file into token-sized chunks, embeds every chunk with a local model, stores the vectors, and returns the closest chunks for a query.

Everything runs on your machine. No text leaves it.

The changes of each version, and how to remove `ostra-daemon` from an earlier version, are in [CHANGELOG.md](CHANGELOG.md).

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [Use as a library](#use-as-a-library)
- [Architecture](#architecture)
- [Development](#development)
- [Evals](#evals)
- [Performance](#performance)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [License](#license)

## Features

- **Text and PDF files.** `.txt`, `.md`, `.csv` and the text layer of `.pdf` files are indexed. A damaged, password-protected or scanned PDF is skipped with a warning and does not stop the run.
- **Token-based chunking** with configurable size and overlap. Token counts come from the embedding model's own tokenizer, so each chunk fits the model's input limit. Markdown files are split at their headings first, with LangChain's text splitters.
- **Resumable ingestion.** Each chunk is stored under its content digest. A rerun skips chunks that are already embedded, so an interrupted run continues where it stopped.
- **Copies shown once.** When several files contain exactly the same chunk text, a search shows it as one result that lists all the files, so copies do not fill the results.
- **Local embeddings with no setup.** The default model, `potion-multilingual-128m`, runs inside ostra on the CPU and supports more than 100 languages. It needs no GPU and no server. Switch to [Ollama](https://ollama.com) with `mxbai-embed-large` or `bge-m3` for larger models.
- **One index for each model.** Vectors of two models never mix, so you can compare models on the same files.
- **Vector search** with cosine distance, from the command line, with plain text or JSON output.
- **SQLite storage with `sqlite-vec`.** Each embedding model has its own database file, with versioned migrations. A file holds a `chunks` table, with the source and title of each file on its chunks, and a `vec0` `vectors` table with the full and the binary quantized vector of each chunk.
- **Owner-only file permissions** on the database, the config file and their folders. Linux and macOS apply these modes. On Windows they have no effect.

## How it works

```
 ┌──────────────┐    ┌──────────┐    ┌───────────┐    ┌──────────────┐
 │ Files        │───►│ Splitter │───►│ Embedding │───►│ Vector store │
 │ txt md csv   │    │ (tokens) │    │   model   │    │    SQLite    │
 │ pdf          │    │          │    │           │    │              │
 └──────────────┘    └──────────┘    └───────────┘    └──────┬───────┘
                                                             │
 ┌──────────────┐    ┌──────────┐    ┌───────────┐           │
 │ Ranked chunks│◄───│  Search  │◄───│ Embedding │◄── query  │
 │ with sources │    │ (cosine) │    │   model   │           │
 └──────────────┘    └────┬─────┘    └───────────┘           │
                          └──────────────────────────────────┘
```

1. A source reads your files and puts them in a bounded queue.
2. The pipeline splits each file into chunks with the model's tokenizer.
3. Chunks with a known digest are skipped.
4. The embedding model embeds each remaining chunk, in the ostra process or on an Ollama server.
5. The store saves the chunk text and its vector in the index of that model.
6. A search embeds the query with the same model and returns the closest chunks, each text once with all its files.

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- `make` (optional, for the shortcuts below)

Nothing else is needed for the default model. On the first index or search, ostra downloads the model from Hugging Face (about 500 MB) into your user cache folder, for example `~/.cache/ostra/models` on Linux. Later runs work offline.

The default model runs on ONNX Runtime, which has wheels for Linux (x86_64 and arm64), macOS on Apple silicon and Windows. Intel Macs can use the Ollama models.

### Optional: Ollama models

For the larger Ollama models, run [Ollama](https://ollama.com) locally or on your network, pull the model and set `embedding_model` in the config file:

```bash
ollama pull mxbai-embed-large
ollama pull bge-m3          # multilingual
```

## Installation

Install the command line tools from GitHub:

```bash
uv tool install 'ostra @ git+https://github.com/zabukovecitdev/ostra'
```


For development, clone the repository instead:

```bash
git clone https://github.com/zabukovecitdev/ostra.git
cd ostra
uv sync
```

## Quick start

```bash
ostra config                  # first time: answer the setup questions step by step
ostra index                   # process the current folder
ostra search "solar system" --limit 3
ostra index report.pdf        # process one file only
ostra search "revenue" report.pdf   # search in that file only
```

### Setting up and changing settings

`ostra config` works in one of two ways. `ostra init` is an alias of `ostra config`, kept for existing scripts.

- **Walkthrough.** When there is no config file, or it has no folders, ostra asks one question at a time, with the current value as the default: the embedding model; for an Ollama model, the server address (ostra checks that the server answers and has the model, and prints the `ollama pull` command when it does not); the folders and whether to include their subfolders; the chunk settings; and the database location. Then it shows a summary.
- **Settings menu.** Otherwise it shows the settings, each with its current value: Embedding model, Folders, Chunk settings and Database. The menu also offers Walk through all settings, Save and exit, and Exit without saving. Your changes collect in the menu until you choose Save and exit.

The model list in the menu shows, for each model, whether it is the current one, how many files its index holds (or "not indexed yet"), and, for Ollama models, whether your Ollama server has the model.

The save step shows one summary of the changes. A change of the model, the folders, the subfolder setting, the chunk settings or the database needs indexing. When folders are set, ostra then asks what to do:

- **Save and index now.** Indexing runs first, and the settings are saved when it finishes.
- **Save, index later.** The settings are saved, and `ostra index` fills the index later.
- **Back to the menu.**

Without such a change, the choices are Save and Back to the menu. Press Ctrl-C at any time to stop without saving.

A model change is safe. With Save and index now, ostra embeds the files with the new model first, and searches keep using the old model until indexing finishes. Ctrl-C or an error saves nothing. The chunks embedded so far stay in the database and are not embedded again, so running `ostra config` again and choosing the same model finishes faster. Ctrl-C during indexing of a change that is not a model keeps the saved settings, and `ostra index` continues. If a custom chunk size does not fit the new model, ostra offers to reset it to the model default.

Shortcuts: `ostra config model`, `ostra config folders`, `ostra config chunks` and `ostra config database` jump straight to one setting, then to the save step. `ostra config --defaults --directory ~/notes` saves the settings without questions and never indexes, which suits scripts.

While it runs, `ostra index` prints a line with a check mark for each file whose chunks changed, and keeps a live line at the bottom with a spinner, the current file, a bar, the count and the elapsed time. Files that did not change are only counted, so a run over an indexed folder prints just the summary. Paths are shown from the current folder. The live line shows only in a terminal; the other lines are printed in a pipe too.

```
✓ notes/2024/meeting.md
✓ papers/attention.pdf
⠹ papers/rag-survey.pdf                     ━━━━━━━━━━━╺━━━━━━━  412/1280 0:00:41
```

To stop a run, press Ctrl-C or send SIGTERM (as `kill`, systemd and Docker do). ostra finishes the file it is embedding, prints the summary and exits with status 130 for Ctrl-C or 143 for SIGTERM. It waits at most 30 seconds for that file; a second Ctrl-C or SIGTERM stops at once. A stopped run removes no files from the index, because the files it did not reach are still there, and the next `ostra index` continues with them. Every chunk is saved as soon as it is embedded, so even a hard stop, such as SIGKILL, which no program can catch, loses at most the chunk that was being embedded.

ostra indexes only when you run `ostra index`. A change of the model, the folders, the subfolder setting, the chunk settings or the database needs a run of `ostra index` to reach the index. The save step of `ostra config` lists these changes and offers to index all configured folders right away. A plain `ostra index` updates only the current folder and adds it to the `directories` list: it embeds the new chunks, removes the outdated chunks of each file it reads, and removes the files under the folder that were deleted or moved. `ostra index --directory PATH` does the same for `PATH`. `ostra index FILE` updates one file and leaves the rest of its folder alone. `ostra index --all` indexes every configured folder and file, and also removes the files that are no longer configured. The files of a configured folder that does not exist, such as a drive that is not connected, are kept. `--reindex` is only needed to embed unchanged chunks again. After a model change, searches find nothing until `ostra index` has filled the index of the new model.

## Configuration

The config file is `config.json` in your user config folder, for example `~/.config/ostra/config.json` on Linux. `ostra config` creates it when you save. `ostra index` and `ostra search` do not create it: without a config file they print `ostra is not set up yet. Run ostra config first.` and exit with status 1. An existing `~/ostra/config.json` from an earlier version is still used when it exists.

| Key | Default | Meaning |
|---|---|---|
| `database_path` | `ostra.db` in your user data folder, for example `~/.local/share/ostra/ostra.db` on Linux | Where the SQLite databases go. Each model has its own file next to this path, named after it and the model, such as `ostra-potion-multilingual-128m.db`. The path itself is not created. |
| `directories` | none | Folders to process. Add at least one before the first run. The top-level `.txt`, `.md`, `.csv` and `.pdf` files are read, and the subfolders too when `recursive` is set. |
| `files` | none | Single files to process besides the folders. `ostra index FILE` adds a file here when no configured folder already offers it. `ostra config folders` asks whether to keep them. |
| `recursive` | `false` | Read the files in the subfolders of each folder too. Hidden subfolders, such as `.git`, are skipped. `ostra index --recursive` and `--no-recursive` override it for one run. |
| `chunk_size_tokens` | not set | Tokens per chunk. When not set, the default of the embedding model applies: 128 for `potion-multilingual-128m`, 510 for `mxbai-embed-large` and `bge-m3`. After a change, run `ostra index` to chunk the files again. The value must fit the model input after its special tokens. |
| `chunk_overlap_tokens` | `50` | Tokens shared by consecutive chunks |
| `chunking_strategy` | `words` | How a file that is not Markdown is split. `words` packs whole words up to the chunk size, so one very long word can make a chunk over it. `words-split-long` does the same but first cuts a word that is over the chunk size. `recursive` splits at paragraphs, then lines, then spaces, then characters (LangChain). `token-windows` cuts fixed windows of model tokens, ignoring words. Markdown files are always split at their headings. After a change, run `ostra index` to chunk the files again. |
| `embedding_model` | `potion-multilingual-128m` | The embedding model. The model decides where it runs; see the table below. Each model has its own database file. `ostra index --model ID` and `ostra search --model ID` override it for one run. |
| `ollama_base_url` | not set | Address of the Ollama server, for example `http://192.168.1.20:11434`. It wins over `OLLAMA_BASE_URL`. The text of your files is sent to this server. Only the Ollama models use it. |
| `binary_search` | `true` | Search in one query: take 20 candidates by the binary quantized vectors (Hamming distance), then rerank them by the full vectors (cosine distance). `false` compares the query with every full vector, which is exact but slower on a large index. `ostra search --no-binary-search` turns it off for one run. |

| Model | Runs in | Languages | Dimensions | Notes |
|---|---|---|---|---|
| `potion-multilingual-128m` (default) | the ostra process, CPU ([FastEmbed](https://github.com/qdrant/fastembed)) | 100+ | 256 | Static embeddings: hundreds of chunks per second on a laptop CPU. Downloaded once on first use. |
| `mxbai-embed-large` | Ollama | English | 1024 | Needs `ollama pull mxbai-embed-large`. |
| `bge-m3` | Ollama | 100+ | 1024 | Needs `ollama pull bge-m3`. |

Config files from earlier versions name `mxbai-embed-large` and keep using it and its existing index. The old `embedding_provider` key is ignored, because the model decides the provider. To move to the default model, set `embedding_model` to `potion-multilingual-128m` and run `ostra index`.

For the Ollama models, the server address comes from the `OLLAMA_BASE_URL` environment variable (default `http://localhost:11434`) unless `ollama_base_url` is set. The model name comes from the model registry. The old `OLLAMA_MODEL` variable is not used any more, and ostra stops with an error when it is set.

## Usage

| Command | Effect |
|---|---|
| `ostra config` | Set up ostra the first time, or open the settings menu to change them. `ostra init` is an alias, kept for existing scripts |
| `ostra config model` | Change only the embedding model, then go to the save step. The same goes for `folders`, `chunks` and `database` |
| `ostra config --defaults` | Save the current settings, or the defaults, without questions and without indexing. Add `--directory PATH` to add a folder |
| `ostra index` | Embed and store the new or changed chunks of the current folder, and add the folder to the `directories` list of the config file |
| `ostra index PATH [PATH ...]` | Index the given folders instead of the current folder, and add them to the `directories` list |
| `ostra index FILE [FILE ...]` | Index only the given `.txt`, `.md`, `.csv` or `.pdf` files. Files and folders can be mixed. A file that no configured folder offers is added to the `files` list, so that `ostra index --all` keeps it up to date |
| `ostra index --directory PATH` | Index one or more folders instead of the current folder, and add them to the `directories` list. Repeat the option for more folders. |
| `ostra index --all` | Index every configured folder and file, and remove the files that are no longer configured |
| `ostra index --reindex` | Embed every chunk again, even those already stored |
| `ostra search "query"` | In a terminal, list the closest chunks with their files, show the text of the highlighted chunk, and open the file you pick. See [Opening results](#opening-results) |
| `ostra search "query" FILE` | Search only the chunks of one indexed file. The query comes first, as in `grep`. The search compares every chunk of the file, so `binary_search` does not matter |
| `ostra search "query" --limit 5` | Show at most 5 chunks |
| `ostra search "query" --no-interactive` | Print the chunks closest to the query, with a similarity percentage and a short preview, instead of the list |
| `ostra search "query" --max-distance 0.4` | Hide chunks whose cosine distance is above 0.4 (0 is the same direction, 2 is opposite) |
| `ostra search "query" --no-binary-search` | Compare the query with every full vector instead of reranking 20 candidates of the binary search |
| `ostra search "query" --full` | Print the whole text of each chunk |
| `ostra search "query" --json` | Print the chunks as a JSON list with the full text |
| `ostra status` | Show the config file, the folders (marking missing ones), the indexed files and chunks of each model (the current model first), how many files in the folders are indexed, new or gone, the database size and whether the Ollama server answers and has the model. Changes nothing |
| `ostra status --json` | Print the same overview as JSON, for scripts |
| `ostra index --database PATH` / `ostra search "query" --database PATH` | Use another database path for one run instead of `database_path` from the config. The model's file goes next to it |

Run `ostra --help` or `ostra index --help` for the full list of options.

### Opening results

When you run `ostra search` in a terminal, it opens a full-screen list of the closest chunks, nearest first. Each row shows the similarity and the file of a chunk, and the start of its text. A file with several close chunks has a row for each. A chunk that several files share has one row with the number of the other files, and their paths show below the list. The whole text of the highlighted chunk shows below the list, with the file, the similarity, how many of the results come from the same file, and the words of the query marked.

- Move with the arrow keys or the mouse. Press Enter, or click a row, to open its file in its default application. For a chunk that several files share, this is the first file. The list stays open, so you can open more files. Press q or Escape to quit.
- The opened application runs apart from the terminal, so its messages, such as `Gtk-WARNING` lines, do not appear in the list.
- When no application opens the file, ostra shows it in its folder in the file manager. This works on macOS and Windows. On Linux, ostra does not wait for `xdg-open`, so it cannot tell when no application opens the file.
- When the file was deleted after indexing, ostra opens its folder.
- On a server without a desktop, where `xdg-open` is missing, ostra says so and names the path.

Files open with `open` on macOS (through `click.launch`), the Windows shell on Windows and a detached `xdg-open` on Linux. The output of `--json` and `--full`, and any output to a pipe or file, stays the plain chunk list. `--interactive` and `--no-interactive` choose the mode yourself.

Makefile shortcuts:

```bash
make run DIRECTORY=~/Documents/notes
make reindex
make search QUERY="transformer attention" LIMIT=3
make help             # list every target
```

## Use as a library

`import ostra` gives you the public interface: the `Index` class with two methods, `embed` and `search`, and the types that they use. Everything else in the package is internal and can change without notice.

```python
from pathlib import Path

import ostra

index = ostra.Index(ostra.SqliteVectorStore(Path("triage.db")))

index.embed(
    [
        ostra.Document(
            source="tickets",
            document_id="T-101",
            title="Login fails",
            text="Users get a 500 error after they enter their password.",
        )
    ]
)

for result in index.search("cannot sign in", limit=5):
    print(result.document.document_id, result.distance, result.text)
```

- `Index` takes any `VectorStore`, an abstract class. `SqliteVectorStore` is the only one so far. Another database is one new `VectorStore` class, whose `collection` method returns a `Collection` for that database.
- `embed` adds to the index. A document with a known `document_id` replaces the stored one, and chunks that are already stored are not embedded again.
- `result.documents` lists every document that contains the same chunk text, and `result.document` is the first of them.
- The library uses the default model and the default settings. It does not read the config file or the `OSTRA_` environment variables of the command line.
- Create one `Index` and reuse it, because it keeps the loaded model. Use it from one thread at a time.
- The SQLite file gets the name of the model too: `triage.db` becomes `triage-potion-multilingual-128m.db`.

## Architecture

```
src/ostra/
├── cli/                   command line: parser, command handlers, search output and result browser, indexing progress, logging
│   └── config/            ostra config: the walkthrough, the settings menu, the setup steps, the draft of the answers, the Prompter and its questionary implementation
├── config/                settings: AppConfig, OllamaSettings, the config file and the constants
├── documents/             Document types, DocumentSource (abstract), the file system source, file readers and the source factory
├── splitting/             Splitter (abstract), the splitters, the splitter registry and factory, ChunkingStrategy
├── embedding/             EmbeddingModel bundle, model factory, model registry (one spec for each model), Vector
│   ├── providers/         EmbeddingProvider (abstract, applies query and document prefixes), FastEmbed and Ollama, the Ollama check
│   └── tokenizers/        Tokenizer (abstract), the tokenizer-file implementation and the tokenizer files
├── indexing/              run_indexing, pipeline, runner, cleanup of removed files
├── index/                 VectorStore and Collection (abstract), ChunkMatch, index statistics and errors
│   └── sqlite/            SQLite + sqlite-vec: SqliteVectorStore with one SqliteCollection for each model, versioned migrations
├── search/                chunk search service
├── status/                ostra status
├── utils/                 hashing, owner-only files
├── document_index.py      Index, the public class of the library
└── index_session.py       builds the embedding model and opens its index at startup
```

A source reads documents in its own thread and puts them in a bounded queue. The pipeline takes them from the queue, and it does not know where they come from. A new source, such as notes or email, is one new `DocumentSource` class. The document ID is the key of the stored chunks. The file system source uses the file path.

The services depend on abstract classes (`DocumentSource`, `EmbeddingProvider`, `VectorStore`, `SearchableCollection`, `WritableCollection`), not on SQLite or Ollama. A new embedding provider is one name in `EmbeddingProviderName` and one builder in `PROVIDER_BUILDERS` of `embedding/embedding_model_factory.py`. A new embedding model is one `EmbeddingModelSpec` in `embedding/embedding_model_registry.py`, which names its provider, plus its `tokenizer.json` file under `embedding/tokenizers/data/`.

Why ostra is built this way, and what each choice costs, is in [DESIGN.md](DESIGN.md).

## Development

```bash
uv sync
make hooks            # install git hooks: checks on commit, tests on push
make check            # lint, format check, type check, complexity check and tests
```

| Command | Effect |
|---|---|
| `make test` | Run the test suite |
| `make lint` | Check the code with ruff |
| `make format` | Format the code with ruff |
| `make typecheck` | Check the types with mypy |
| `make complexity` | Check the cognitive complexity of each function with complexipy. The limit is 15 |
| `make check` | Run the lint, format check, type check, complexity check and tests |
| `make evals potion-chunk128` | Run the retrieval evals of a run folder, here `evals/runs/potion-chunk128`. `bge-m3-chunk510` and `mxbai-chunk510` need Ollama. `make evals` without a name runs every folder, lists the failed runs at the end and writes the report |
| `make report` | Put the newest result of every eval run in one table, [evals/RESULTS.md](evals/RESULTS.md), and the same rows in [evals/results.csv](evals/results.csv) |

The suite runs 661 tests. The tests call neither Ollama nor Hugging Face: they use fake embedding models and local tokenizer files. The `ostra config` tests answer the questions with a scripted prompter.

CI runs the same checks as `make check` on Linux, macOS and Windows for each push to `master` and for each pull request.

## Evals

`make evals <run>` indexes the dataset that `evals/runs/<run>/config.json` names into a new database in the run folder, asks every question of the dataset and writes the rank of the expected file to a new file in `evals/results/`, the one folder for all results, named after the start time, the run, the git commit and an optional label (`make evals <run> LABEL=new-chunker`). It prints one line for each of its seven steps. Datasets (`evals/datasets/`) hold the documents and questions and stay fixed; runs (`evals/runs/`) hold the settings, so runs on the same dataset compare side by side in the report. See [evals/README.md](evals/README.md).

## Performance

Measured on the development machine with `mxbai-embed-large` on a local Ollama server:

| Measure | Result |
|---|---|
| Embedding one full-size chunk (510 tokens) | median 115 ms |
| Embedding and storing 1 MB of text (408 chunks) | 48 s |
| Reindex of a 440 KB novel (243 chunks) | 28 s |
| Search | 1.4 ms (query embedding adds about 25 ms) |

More detail is in [reports/embedding-timing.md](reports/embedding-timing.md).

## Known limitations

- Office files are skipped. Only the text layer of a PDF is read: a scanned PDF has none and needs OCR, which ostra does not do. Search results name the PDF file, not the page.
- A moved file is embedded again under its new path. Its old path is removed.
- The chunk digests are SHA-256 of the chunk text. Identical text in two files is stored once per file path, and a search shows it once.
- Only identical chunk texts are shown once. A copy with a small edit, or with its text shifted across the chunk borders, is a result of its own.

## Roadmap

- Move detection, so that a moved file is not embedded again
- Answer generation that cites the source file of each chunk
- A content-addressed chunk store that shares vectors between identical text

## License

ostra is released under the [MIT License](LICENSE).

The `potion-multilingual-128M` tokenizer file is MIT licensed by Minish Lab; see its [SOURCE.md](src/ostra/embedding/tokenizers/data/potion-multilingual-128M/SOURCE.md). The `mxbai-embed-large-v1` tokenizer file has its own license. See [src/ostra/embedding/tokenizers/data/mxbai-embed-large-v1/LICENSE.txt](src/ostra/embedding/tokenizers/data/mxbai-embed-large-v1/LICENSE.txt).
