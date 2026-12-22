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
- **Near-duplicate detection.** A new chunk that is almost the same as a stored chunk of another file is not embedded and not stored, so copies do not fill the search results. `ostra index` prints each skipped chunk. It uses MinHash signatures and locality-sensitive hashing (LSH).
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
3. Chunks with a known digest are skipped. A new chunk that is a near-duplicate of a stored chunk of another file is skipped too.
4. The embedding model embeds each remaining chunk, in the ostra process or on an Ollama server.
5. The store saves the chunk text, its vector and its MinHash signature in the index of that model.
6. A search embeds the query with the same model and returns the closest chunks.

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

ostra indexes only when you run `ostra index`. A change of the model, the folders, the subfolder setting, the chunk settings or the database needs a run of `ostra index` to reach the index. The save step of `ostra config` lists these changes and offers to index all configured folders right away. A plain `ostra index` updates only the current folder and adds it to the `directories` list: it embeds the new chunks, removes the outdated chunks of each file it reads, and removes the files under the folder that were deleted or moved. `ostra index --directory PATH` does the same for `PATH`. `ostra index --all` indexes every configured folder, and also removes the files of the folders that are no longer configured. The files of a configured folder that does not exist, such as a drive that is not connected, are kept. `--reindex` is only needed to embed unchanged chunks again. After a model change, searches find nothing until `ostra index` has filled the index of the new model.

## Configuration

The config file is `config.json` in your user config folder, for example `~/.config/ostra/config.json` on Linux. `ostra config` creates it when you save. `ostra index` and `ostra search` do not create it: without a config file they print `ostra is not set up yet. Run ostra config first.` and exit with status 1. An existing `~/ostra/config.json` from an earlier version is still used when it exists.

| Key | Default | Meaning |
|---|---|---|
| `database_path` | `ostra.db` in your user data folder, for example `~/.local/share/ostra/ostra.db` on Linux | Where the SQLite databases go. Each model has its own file next to this path, named after it and the model, such as `ostra-potion-multilingual-128m.db`. The path itself is not created. |
| `directories` | none | Folders to process. Add at least one before the first run. The top-level `.txt`, `.md`, `.csv` and `.pdf` files are read, and the subfolders too when `recursive` is set. |
| `recursive` | `false` | Read the files in the subfolders of each folder too. Hidden subfolders, such as `.git`, are skipped. `ostra index --recursive` and `--no-recursive` override it for one run. |
| `chunk_size_tokens` | not set | Tokens per chunk. When not set, the default of the embedding model applies: 128 for `potion-multilingual-128m`, 510 for `mxbai-embed-large` and `bge-m3`. After a change, run `ostra index` to chunk the files again. The value must fit the model input after its special tokens. |
| `chunk_overlap_tokens` | `50` | Tokens shared by consecutive chunks |
| `chunking_strategy` | `words` | How a file that is not Markdown is split. `words` packs whole words up to the chunk size, so one very long word can make a chunk over it. `words-split-long` does the same but first cuts a word that is over the chunk size. `recursive` splits at paragraphs, then lines, then spaces, then characters (LangChain). `token-windows` cuts fixed windows of model tokens, ignoring words. Markdown files are always split at their headings. After a change, run `ostra index` to chunk the files again. |
| `embedding_model` | `potion-multilingual-128m` | The embedding model. The model decides where it runs; see the table below. Each model has its own database file. `ostra index --model ID` and `ostra search --model ID` override it for one run. |
| `ollama_base_url` | not set | Address of the Ollama server, for example `http://192.168.1.20:11434`. It wins over `OLLAMA_BASE_URL`. The text of your files is sent to this server. Only the Ollama models use it. |
| `near_duplicate_detection` | `true` | Skip a new chunk that is almost the same as a stored chunk of another file. See [Near-duplicate chunks](#near-duplicate-chunks). |
| `near_duplicate_threshold` | `0.85` | The lowest estimated similarity, above 0 and at most 1, that counts as a near-duplicate. A higher value skips fewer chunks. |
| `binary_search` | `true` | Search in one query: take 20 candidates by the binary quantized vectors (Hamming distance), then rerank them by the full vectors (cosine distance). `false` compares the query with every full vector, which is exact but slower on a large index. `ostra search --no-binary-search` turns it off for one run. |

| Model | Runs in | Languages | Dimensions | Notes |
|---|---|---|---|---|
| `potion-multilingual-128m` (default) | the ostra process, CPU ([FastEmbed](https://github.com/qdrant/fastembed)) | 100+ | 256 | Static embeddings: hundreds of chunks per second on a laptop CPU. Downloaded once on first use. |
| `mxbai-embed-large` | Ollama | English | 1024 | Needs `ollama pull mxbai-embed-large`. |
| `bge-m3` | Ollama | 100+ | 1024 | Needs `ollama pull bge-m3`. |

Config files from earlier versions name `mxbai-embed-large` and keep using it and its existing index. The old `embedding_provider` key is ignored, because the model decides the provider. To move to the default model, set `embedding_model` to `potion-multilingual-128m` and run `ostra index`.

For the Ollama models, the server address comes from the `OLLAMA_BASE_URL` environment variable (default `http://localhost:11434`) unless `ollama_base_url` is set. The model name comes from the model registry. The old `OLLAMA_MODEL` variable is not used any more, and ostra stops with an error when it is set.

### Near-duplicate chunks

`ostra index` compares each new chunk with the stored chunks of the other files. When the estimated similarity is at least `near_duplicate_threshold`, the chunk is not embedded and not stored, and the run prints it under its file. A file that stored nothing, because every new chunk was a near-duplicate, is marked with `≈` instead of `✓` and counts as unchanged:

```
≈ notes/meeting-copy.md
  ~ chunk 3 matches notes/meeting.md (similarity 0.91): "Agenda: review the Q3 budget and the hiring plan for..."
Nothing to index: 24 files up to date.
Skipped 1 near-duplicate chunk in 1 document.
```

The similarity is the Jaccard similarity of the sets of 3-word shingles of the two chunks, as a MinHash signature with 128 values estimates it. An LSH index finds the candidates, so a chunk is not compared with every stored chunk. Exact copies are near-duplicates too, with a similarity of 1.00.

- Nothing is stored for a skipped chunk, so each run checks it again and prints it again. When the file of the matched chunk is deleted or moved, the run removes it and then indexes the skipped file again, so it is stored in the same run. When the matched chunk is only changed, the skipped chunk is stored on the next run.
- The chunks of the same file are not compared with each other. An edited chunk replaces its old version.
- The signature of each stored chunk is kept in the database (512 bytes per chunk), so a run does not compute it again.
- Only new chunks are checked. Copies that were stored before are removed by `ostra index --reindex`.

## Usage

| Command | Effect |
|---|---|
| `ostra config` | Set up ostra the first time, or open the settings menu to change them. `ostra init` is an alias, kept for existing scripts |
| `ostra config model` | Change only the embedding model, then go to the save step. The same goes for `folders`, `chunks` and `database` |
| `ostra config --defaults` | Save the current settings, or the defaults, without questions and without indexing. Add `--directory PATH` to add a folder |
| `ostra index` | Embed and store the new or changed chunks of the current folder, and add the folder to the `directories` list of the config file |
| `ostra index PATH [PATH ...]` | Index the given folders instead of the current folder, and add them to the `directories` list |
| `ostra index --directory PATH` | Index one or more folders instead of the current folder, and add them to the `directories` list. Repeat the option for more folders. |
| `ostra index --all` | Index every configured folder, and remove the files of the folders that are no longer configured |
| `ostra index --reindex` | Embed every chunk again, even those already stored |
| `ostra search "query"` | In a terminal, list the closest chunks with their files, show the text of the highlighted chunk, and open the file you pick. See [Opening results](#opening-results) |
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

When you run `ostra search` in a terminal, it opens a full-screen list of the closest chunks, nearest first. Each row shows the similarity and the file of a chunk, and the start of its text. A file with several close chunks has a row for each. The whole text of the highlighted chunk shows below the list, with the file, the similarity, how many of the results come from the same file, and the words of the query marked.

- Move with the arrow keys or the mouse. Press Enter, or click a row, to open its file in its default application. The list stays open, so you can open more files. Press q or Escape to quit.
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
├── indexing/              run_indexing, pipeline, runner, near-duplicate detector, cleanup of removed files
├── index/                 the index interfaces, ChunkMatch, index statistics and errors
│   └── sqlite/            SQLite + sqlite-vec: SqliteChunkStore with one SqliteModelIndex for each model, versioned migrations
├── search/                chunk search service
├── status/                ostra status
├── utils/                 hashing, owner-only files
└── index_session.py       builds the embedding model and opens its index at startup
```

A source reads documents in its own thread and puts them in a bounded queue. The pipeline takes them from the queue, and it does not know where they come from. A new source, such as notes or email, is one new `DocumentSource` class. The document ID is the key of the stored chunks. The file system source uses the file path.

The services depend on abstract classes (`DocumentSource`, `EmbeddingProvider`, `ChunkSearchIndex`, `ChunkWriteIndex`, `ChunkSignatureIndex`), not on SQLite or Ollama. A new embedding provider is one name in `EmbeddingProviderName` and one builder in `PROVIDER_BUILDERS` of `embedding/embedding_model_factory.py`. A new embedding model is one `EmbeddingModelSpec` in `embedding/embedding_model_registry.py`, which names its provider, plus its `tokenizer.json` file under `embedding/tokenizers/data/`.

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

The suite runs 683 tests. The tests call neither Ollama nor Hugging Face: they use fake embedding models and local tokenizer files. The `ostra config` tests answer the questions with a scripted prompter.

CI runs the same checks as `make check` on Linux, macOS and Windows for each push to `master` and for each pull request.

## Evals

`make evals <run>` indexes the dataset that `evals/runs/<run>/config.json` names into a new database in the run folder, asks every question of the dataset and writes the rank of the expected file to a new file in `evals/results/`, the one folder for all results, named after the start time, the run, the git commit and an optional label (`make evals <run> LABEL=new-chunker`). It prints one line for each of its seven steps. Datasets (`evals/datasets/`) hold the documents and questions and stay fixed; runs (`evals/runs/`) hold the settings, so runs on the same dataset compare side by side in the report. See [evals/README.md](evals/README.md).

### Results

Every version searched the 609 English news articles of MultiHop-RAG with the same 2,255 questions. Top@k is the share of questions with a right article among the first k results, and MRR is the mean of 1/rank. `mxbai-chunk510` scored best. It uses `mxbai-embed-large`, an English model, so these numbers say nothing about other languages.

The best run of each model, with the case of the text kept:

| Model | Run | Top@1 | Top@3 | Top@5 | Top@10 | MRR |
|---|---|---|---|---|---|---|
| `mxbai-embed-large` | `mxbai-chunk510` | 63.1% | 87.1% | 93.0% | 98.7% | 0.760 |
| `bge-m3` | `bge-m3-chunk510` | 61.1% | 85.4% | 91.9% | 98.3% | 0.745 |
| `potion-multilingual-128m` | `potion-chunk128-recursive` | 47.3% | 70.8% | 81.1% | 91.8% | 0.620 |

![Top@1 to Top@10 of every run that keeps the case, one line per run, colored by model](evals/top-k.png)

<details>
<summary>All 24 versions, best MRR first</summary>

The text column says whether the text was lowercased before it was embedded, which ostra does not do.

| Run | Text | Chunking | Chunk | Overlap | Search | Top@1 | Top@3 | Top@5 | Top@10 | MRR |
|---|---|---|---|---|---|---|---|---|---|---|
| `mxbai-chunk510` | Case kept | `words` | 510 | 50 | Exact | 63.1% | 87.1% | 93.0% | 98.7% | 0.760 |
| `mxbai-chunk510` | Documents lowercased | `words` | 510 | 50 | Exact | 63.1% | 87.1% | 93.0% | 98.7% | 0.760 |
| `bge-m3-chunk510` | Case kept | `words` | 510 | 50 | Exact | 61.1% | 85.4% | 91.9% | 98.3% | 0.745 |
| `bge-m3-chunk510-binary` | Case kept | `words` | 510 | 50 | Binary, then rerank | 61.0% | 85.2% | 91.7% | 97.9% | 0.744 |
| `bge-m3-chunk510` | Documents and questions lowercased | `words` | 510 | 50 | Exact | 60.2% | 84.2% | 92.1% | 98.1% | 0.737 |
| `bge-m3-chunk510` | Documents lowercased | `words` | 510 | 50 | Exact | 59.0% | 84.6% | 92.5% | 98.5% | 0.731 |
| `bge-m3-chunk510-binary` | Documents lowercased | `words` | 510 | 50 | Binary, then rerank | 59.0% | 84.6% | 92.3% | 98.1% | 0.729 |
| `potion-chunk128-recursive` | Case kept | `recursive` | 128 | 50 | Exact | 47.3% | 70.8% | 81.1% | 91.8% | 0.620 |
| `potion-chunk128` | Documents and questions lowercased | `words` | 128 | 50 | Exact | 45.8% | 71.7% | 80.5% | 91.4% | 0.612 |
| `potion-chunk256` | Case kept | `words` | 256 | 50 | Exact | 45.8% | 71.6% | 81.7% | 90.9% | 0.612 |
| `potion-chunk128-token-windows` | Case kept | `token-windows` | 128 | 50 | Exact | 44.6% | 72.6% | 82.1% | 92.8% | 0.608 |
| `potion-chunk128` | Case kept | `words` | 128 | 50 | Exact | 44.3% | 71.8% | 81.8% | 92.5% | 0.605 |
| `potion-chunk128-words-split-long` | Case kept | `words-split-long` | 128 | 50 | Exact | 44.3% | 71.8% | 81.8% | 92.5% | 0.605 |
| `potion-chunk512-token-windows` | Case kept | `token-windows` | 512 | 50 | Exact | 44.0% | 71.2% | 81.7% | 90.5% | 0.600 |
| `potion-chunk512` | Case kept | `words` | 512 | 50 | Exact | 43.8% | 71.2% | 82.0% | 90.5% | 0.599 |
| `potion-chunk512-words-split-long` | Case kept | `words-split-long` | 512 | 50 | Exact | 43.8% | 71.2% | 82.0% | 90.5% | 0.599 |
| `potion-chunk128-overlap0` | Case kept | `words` | 128 | 0 | Exact | 43.8% | 70.5% | 81.1% | 91.5% | 0.598 |
| `potion-chunk512-recursive` | Case kept | `recursive` | 512 | 50 | Exact | 43.8% | 70.3% | 80.3% | 91.0% | 0.596 |
| `potion-chunk128-binary` | Case kept | `words` | 128 | 50 | Binary, then rerank | 43.5% | 69.5% | 78.9% | 89.3% | 0.588 |
| `potion-chunk128` | Documents lowercased | `words` | 128 | 50 | Exact | 41.0% | 66.1% | 78.4% | 89.8% | 0.570 |
| `potion-chunk512` | Documents lowercased | `words` | 512 | 50 | Exact | 40.0% | 67.5% | 79.3% | 89.8% | 0.566 |
| `potion-chunk128-overlap0` | Documents lowercased | `words` | 128 | 0 | Exact | 39.9% | 66.4% | 78.6% | 90.4% | 0.562 |
| `potion-chunk256` | Documents lowercased | `words` | 256 | 50 | Exact | 39.2% | 67.0% | 78.5% | 90.2% | 0.559 |
| `potion-chunk128-binary` | Documents lowercased | `words` | 128 | 50 | Binary, then rerank | 39.1% | 64.4% | 76.3% | 87.7% | 0.550 |

</details>

These tables are a snapshot from December 2026. [evals/RESULTS.md](evals/RESULTS.md) has the newest result of every run.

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
- The chunk digests are SHA-256 of the chunk text. Identical text in two files is stored once per file path when `near_duplicate_detection` is off.
- The near-duplicate similarity is an estimate. Near the threshold, a chunk can be skipped or stored by a small margin.

## Roadmap

- Move detection, so that a moved file is not embedded again
- Answer generation that cites the source file of each chunk
- A content-addressed chunk store that shares vectors between identical text

## License

ostra is released under the [MIT License](LICENSE).

The `potion-multilingual-128M` tokenizer file is MIT licensed by Minish Lab; see its [SOURCE.md](src/ostra/embedding/tokenizers/data/potion-multilingual-128M/SOURCE.md). The `mxbai-embed-large-v1` tokenizer file has its own license. See [src/ostra/embedding/tokenizers/data/mxbai-embed-large-v1/LICENSE.txt](src/ostra/embedding/tokenizers/data/mxbai-embed-large-v1/LICENSE.txt).
