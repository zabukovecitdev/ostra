# Changelog

All notable changes to ostra are listed in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). ostra has no tagged release yet, so every change is under Unreleased.

## [Unreleased]

### Added

- `ostra config` replaces `ostra init`, which stays as an alias. The first run, or a config file without folders, walks through every setting; after that it opens a settings menu that shows each setting with its value (model, folders, chunk settings, database) and offers to walk through all of them, save, or exit without saving. `ostra config model`, `folders`, `chunks` and `database` jump to one setting. The model list shows which model is current, how many files its index holds and, for Ollama models, whether the server has the model. The save step offers to save and index now, save and index later, or go back to the menu. A model change with index now embeds with the new model first and saves the settings only when indexing finishes, so a failure or a stop keeps the old model. A chunk size that does not fit a newly chosen model is offered to be reset to the model default.
- Each chunk is normalized before it is hashed, checked for near-duplicates, embedded and stored: CRLF and CR become LF, each run of other whitespace becomes one space, the text is composed to Unicode NFC and the ends are stripped. A chunk that is empty after that is skipped. The case is kept: casefolding the chunks cost potion 0.03 to 0.05 MRR and bge-m3 0.014 in the evals, and casefolding the queries too did not win it back. The chunk digests change, so run `ostra index --reindex`. The eval results with and without normalization and casefolding are in `evals/results`. `IngestionPipeline` takes a `normalize_chunk` callable.
- The `chunking_strategy` setting picks how files that are not Markdown are split: `words` (the default, unchanged), `words-split-long` (cuts a word that is over the chunk size into the longest pieces that fit, found by binary search with the model's token count), `recursive` (LangChain's `RecursiveCharacterTextSplitter` at paragraphs, lines, spaces and characters, with the model's token count) and `token-windows` (windows of exactly the chunk size in model tokens with the overlap, sliced from the original text by the tokenizer's offsets). `Tokenizer` has a new `token_spans` method for it. `build_splitters` takes the strategy and builds its splitter, `RecursiveSplitter` or `TokenWindowSplitter` for the new ones, once for the run.
- Eval results record the `chunking_strategy`, and the `indexing` block records the stored `chunks`, the `over_budget_chunks` with more tokens than the chunk size, and the `max_chunk_tokens` and `mean_chunk_tokens`. The report has Chunking, Chunks and Over budget columns, and `results.csv` has `chunking`, `chunks` and `over_budget_chunks`. New runs try each strategy at 128 and 512 tokens: `potion-chunk{128,512}-{words-split-long,recursive,token-windows}`.

### Changed

- The package is grouped by feature instead of by kind of code. `models/`, `enums/`, `errors/`, `providers/`, `repositories/` and `services/` are replaced by `config/`, `documents/`, `splitting/`, `embedding/` (with `providers/` and `tokenizers/`), `indexing/`, `index/` (with `sqlite/`), `search/` and `status/`. `constants.py` moved to `config/`, `index_session.py` to the top level, and the logging setup of `ostra.cli` to `ostra.cli.logging_setup`. Every import path changed; behaviour is the same. The tests are in folders that match the packages.
- Markdown files (`.md`, `.markdown`) are chunked by their headings: LangChain's `MarkdownHeaderTextSplitter` cuts a file at its `#`, `##` and `###` headings, and `RecursiveCharacterTextSplitter` splits a section that is over the token budget at paragraphs, then lines, then words, with the model's tokenizer and the configured overlap. Each chunk keeps its heading line and its line breaks. Every other file is chunked by words as before, so its chunks do not change. The chunkers are now called splitters, after LangChain's text splitters, and the `Splitter` base class has `split_text`. `build_splitters` builds each splitter once, with the chunk size, overlap and tokenizer, into a `SplitterRegistry`; the pipeline looks up the splitter of each document with `splitters.get(extension)`, the extension of its ID. The next `ostra index` embeds the Markdown files again. `langchain-text-splitters` is a direct dependency.
- Each embedding model has its own SQLite database file next to `database_path`, named after it and the model, such as `ostra-potion-multilingual-128m.db` for the default `ostra.db`. A file has fixed tables: `index_metadata` with the model ID, dimensions and fingerprint, `chunks`, which now also holds the `source` and `title` of each document, and the `vec0` table `vectors`. The `model_indexes` registry, the numbered `chunks_N` and `vectors_N` tables, the `documents` table and the migrations of the old single-file layout are gone, and so are the upgrades for chunk tables without a signature column or vector tables without the binary column. An existing `ostra.db` is no longer read: run `ostra index` to build the new files, then delete it. `ostra status` shows the folder of the databases and adds up their sizes. A search with a model that has no database yet ends with a message instead of a traceback. The evals build `ostra-<model>.db` in the run folder.
- `ostra search` and the evals search by the binary column first: one query takes the 20 closest chunks by Hamming distance in a CTE, or `--limit` chunks when that is larger, and reranks them by the cosine distance of the full vectors. On 20,000 random 1024-dimension vectors it took 2 ms instead of 30 ms. The new `binary_search` setting (default `true`) and `ostra search --no-binary-search` turn it off, which compares the query with every full vector as before. An index without the binary column, from before the next `ostra index`, is searched by the full vectors.
- The first Ctrl-C or SIGTERM during `ostra index` stops the run after the current file instead of at once. ostra waits at most 30 seconds for that file, prints the summary and exits with status 130 for Ctrl-C or 143 for SIGTERM. A second signal, or the end of the 30 seconds, stops at once. A stopped run removes no files from the index, because the files that it did not reach are still there. The pipeline takes a `should_stop` callback, asked before each document.
- `ostra index` shows its progress with Rich instead of a tqdm bar. Each file whose chunks changed gets a `✓` line when it is done, and a live line at the bottom shows a spinner, the current file, a bar, the count and the elapsed time. Unchanged files are only counted, and the run ends with a summary such as `Indexed 3 files, 1,240 unchanged.` or `Nothing to index: 1,243 files up to date.` A file that stored nothing because all its new chunks were near-duplicates is marked `≈`, with its skipped chunks below it. Paths in a run are shown from the current folder. Log lines, such as the one about loading the model, print above the live line instead of through it. The pipeline's `on_document_processed` callback now receives a `ProcessedDocument` with the counts of embedded, removed and skipped chunks, instead of the document ID. `rich` is a direct dependency, and `tqdm` is no longer one.
- The old eval datasets (`wiki-v1`, `wiki-v2`, `mixed-sl-en-v1`) and runs (`v1-baseline` to `v13-multihop-potion`) are removed; they stay in the git history. The runs are now `potion-chunk128`, `potion-chunk128-overlap0`, `potion-chunk256`, `potion-chunk512`, `bge-m3-chunk510` and `mxbai-chunk510`, all on `multihop-rag-v1`.
- The eval runner reads as its seven steps, and prints one line for each step as it runs: read the config, read the questions, load the model, create an empty database, index, ask the questions, score and save. The dataset and the scoring code moved to `evals/dataset.py` and `evals/scoring.py`.
- Every eval result has a descriptive name: the start time, the run, the commit, `uncommitted` when the code had uncommitted changes, and an optional label, such as `20261206T101500Z-v4-potion-wiki-v2-3ace3fc1e395-new-chunker.json`. The result holds the same `name` and the `label`. Give a label with `make evals <run> LABEL=new-chunker`. A run no longer writes `output.json`: the newest file in `results/` is the last result. The old `output.json` files moved to `results/`, and the old result files were renamed.
- The `system` block of an eval result says whether there were uncommitted changes, but no longer hashes them.
- The Ollama check before an eval run moved to `ostra.services.setup.ollama_check.require_ollama_model`, and stops with the same messages as `ostra index`.

- `ostra search` in a terminal shows a full-screen list of the closest chunks instead of a list of files. Each row shows the file and the start of the chunk, and the whole text of the highlighted chunk shows below the list with the query words marked. Enter or a click opens the file, q or Escape quits. The list uses Textual. `--limit` now counts chunks in both modes.

### Fixed

- Ctrl-C ends any command with `Stopped.` and exit status 130 instead of a `KeyboardInterrupt` traceback, also while ostra is still starting. The `ostra` command now starts at `ostra.cli.entry_point:run`, which catches it.
- `ostra status`, and every other command, starts faster, because FastEmbed and onnxruntime are imported only when a model loads, Textual only when the search browser opens, and questionary only when `ostra init` asks. On the first run after an install, `ostra status` printed nothing for several seconds while Python compiled these packages: 5.8 s before and 2.2 s now on a test machine, and 1.1 s before and 0.8 s now on later runs.
- On Linux, the application that opens a search result no longer writes to the terminal. Its messages, such as `Gtk-WARNING` lines, broke the redraw of the result list, which then showed the list several times.

### Added

- The vector table of each model index has an `embedding_binary bit[dimensions]` column with a binary quantized copy of every vector, made by sqlite-vec's `vec_quantize_binary`: one bit for each dimension, 1 when the value is positive. It takes 128 bytes for a 1024-dimension vector instead of 4 KB, and a KNN query on it ranks by Hamming distance. The next `ostra index` rebuilds a vector table from an earlier version with the column and keeps its vectors. A model whose dimensions are not a multiple of 8 gets no binary column. Search still uses the float vectors.
- The eval runs `potion-chunk128-binary` and `bge-m3-chunk510-binary` search by the binary vectors first, and compare with `potion-chunk128` and `bge-m3-chunk510`, which set `binary_search` off. Every run sets it explicitly. The report has a Binary search column. All runs turn near-duplicate detection off, so that every article is indexed in full.
- The eval report shows the label of a result in bold next to the run name. The result of `potion-chunk128` is labelled `baseline`.
- All eval results are in one place: every run writes its result to `evals/results/` instead of a `results/` folder in its run folder, and `make report` writes the table of the newest result of each run to `evals/RESULTS.md` and the same rows to `evals/results.csv` (one line per run, for a spreadsheet). Only the newest result of each current run is kept.
- `make report` puts the newest result of every eval run in one table, `evals/RESULTS.md`: a row for each run, with hit@1, hit@3, hit@5, MRR, not found, the model, chunk size, overlap, near-duplicate detection, language, index time, database size and search time, and a table of each question type. `make evals` writes it after the runs.
- Every eval result records the size of the database (`indexing.database_bytes`) and the language of the dataset (`dataset.language`, from the new `dataset.json` of a dataset).
- The `multihop-rag-v1` eval dataset: 609 news articles and 2,255 questions from MultiHop-RAG (ODC-BY). It is not committed: `make datasets`, or the first run that uses it, downloads it from Hugging Face at a fixed commit and checks the SHA-256 of the files. The run `v13-multihop-potion` uses it.
- The `expected` field of an eval task can list several files. The task counts as found at the rank of the best-ranked one.
- `DESIGN.md` explains the main design decisions, why each was made and what it costs: the default model and its chunk size, SQLite with `sqlite-vec`, one database file for each model, binary search with a rerank, near-duplicate detection, the removal of missing files, the PDF reader, indexing on request, the command line interface and the evals.
- `ostra index --all` indexes every configured folder and removes the files of the folders that are no longer configured.
- The `mixed-sl-en-v1` eval dataset: 25 documents and 76 questions in Slovene and English. Each task has a `group`, such as `sl-en`, and `output.json` totals each group in `groups`. The runs `v6-bge-m3` to `v12-mixed-bge-m3` compare models and chunk sizes.
- An eval run with an Ollama model checks the server and the model before it indexes, and stops with a clear message.
- `make evals` without a run name runs every run folder and lists the failed runs at the end.
- `ostra status` shows the config file, the configured folders (marking the missing ones), the number of indexed files and chunks of each model with the time of the last indexing (the current model first), how many files in the folders are indexed, not indexed yet or no longer there, the size of the database, and the Ollama address with whether the server answers and has the model. It changes nothing, and does not create the database. `--json` prints the same overview for scripts.
- PDF files are indexed. ostra reads their text layer with pypdfium2, page by page. A damaged, password-protected or scanned PDF is skipped with a warning and does not stop the run.
- `ostra index` skips a new chunk that is almost the same as a stored chunk of another file. The chunk is not embedded and not stored. The run prints each skipped chunk under its file, with the matched file and the estimated similarity, and the count at the end. The detection uses MinHash signatures of 3-word shingles and LSH (`datasketch`). The signature of each stored chunk is kept in the database. The `near_duplicate_detection` and `near_duplicate_threshold` config keys control it. (#23)
- The `wiki-v2` eval dataset: `wiki-v1` plus `ipcc_edited.txt`, a lightly edited copy of `ipcc.txt`, to test near-duplicate detection. The runs `v4-potion-wiki-v2` and `v5-potion-wiki-v2-near-duplicates` use it with the detection off and on. Eval run configs accept `near_duplicate_detection`. (#23)
- `ostra index` removes the chunks of files that were deleted, of the old path of moved files, and of files in folders removed from the settings, and reports the number of removed files. `ostra index --directory PATH` removes only the missing files under `PATH`. The files of a configured folder that does not exist are kept. (#12)
- Every eval run also keeps its result in `results/` in the run folder, in a file named after the start time and the git commit, such as `20261126T231245Z-b7d489ac643b.json`. `output.json` still holds the last result. (#20)
- Every eval `output.json` records the version of the code that ran it: the git commit and branch, whether files that affect results had uncommitted changes (with a hash of them), and the ostra, Python and library versions. The report prints the commit. (#9)
- `ostra search` in a terminal lists each matching file once, nearest first, and opens the file you pick in its default application. `--interactive` and `--no-interactive` choose the mode. Piped output, `--json` and `--full` print the chunk list as before. (#8)
- `ostra init` sets up the embedding model, the Ollama server address, the folders, the subfolder setting, the chunk settings and the database step by step. It saves only when you confirm. `ostra init --defaults` saves without questions, for scripts. (#5)
- After a change of the model, the folders, the subfolder setting, the chunk settings or the database, `ostra init` lists the changes and offers to run `ostra index`. (#6)
- The `recursive` config key, and `ostra index --recursive` and `--no-recursive` to override it for one run. (#5)
- The `potion-multilingual-128m` embedding model. It runs in the ostra process on the CPU through FastEmbed, supports more than 100 languages and needs no GPU and no server. It downloads once from Hugging Face on first use. (#4)
- Versioned retrieval evals. Datasets in `evals/datasets/` stay fixed, and each run folder in `evals/runs/` holds its settings and results. Run one with `make evals <run>`. (#3)
- The `bge-m3` Ollama model, with one index for each embedding model in the database.
- The `--database` option of `ostra index` and `ostra search`, to use another database file for one run.

### Changed

- `ostra index` without folders indexes the current folder instead of the configured folders. `ostra index` adds each folder that it indexes to the `directories` list of the config file. Use `ostra index --all` for the configured folders.
- The default chunk size of `potion-multilingual-128m` is 128 tokens instead of 510. In the evals, 128-token chunks raised hit@1 from 77% to 93%. Run `ostra index --all` to chunk the files again.
- `potion-multilingual-128m` is the default embedding model. Config files that name `mxbai-embed-large` keep using it and its existing index. (#4)
- The model decides where it runs. The `embedding_provider` config key is ignored. (#4)

### Fixed

- `ostra search` and `ostra index` print a short message that names the Ollama address and the model when the Ollama server does not answer, instead of a traceback, and exit with status 1.
- When the Ollama server does not have the model, `ostra search` and `ostra index` print the server address and the `ollama pull` command that downloads the model, instead of a traceback, and exit with status 1.

### Removed

- The `ostra-daemon` command, its systemd user service and the background indexing question of `ostra init`. Run `ostra index` after you change files or settings. (#6)

  If you installed the service, remove it, because systemd keeps restarting a command that no longer exists. Before you upgrade, run `ostra-daemon uninstall`. After an upgrade, run:

  ```bash
  systemctl --user disable --now ostra-daemon.service
  rm ~/.config/systemd/user/ostra-daemon.service
  systemctl --user daemon-reload
  ```

- The desktop GUI, the `ostra-app` command and the `nicegui` extra. (#2)
- The `ostra eval` command. The versioned evals replace it.
- The Chroma backend and the `database_backend` setting. SQLite is the only store.
