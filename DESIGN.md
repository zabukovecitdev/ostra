# Design decisions

This file explains the choices that shape ostra: what was chosen, why, and what it costs. The code shows how each choice is built. The [CHANGELOG](CHANGELOG.md) lists when it changed. The pull requests linked below have the details.

## Contents

- [Everything runs on your machine](#everything-runs-on-your-machine)
- [A small static model is the default](#a-small-static-model-is-the-default)
- [128-token chunks for the default model](#128-token-chunks-for-the-default-model)
- [Chunks are cut by the model's own tokenizer](#chunks-are-cut-by-the-models-own-tokenizer)
- [SQLite with sqlite-vec is the only store](#sqlite-with-sqlite-vec-is-the-only-store)
- [One index for each model](#one-index-for-each-model)
- [Chunks are keyed by a digest and saved one at a time](#chunks-are-keyed-by-a-digest-and-saved-one-at-a-time)
- [Near-duplicates are skipped with MinHash and LSH](#near-duplicates-are-skipped-with-minhash-and-lsh)
- [Missing files are removed only after a complete run](#missing-files-are-removed-only-after-a-complete-run)
- [PDF text comes from pypdfium2](#pdf-text-comes-from-pypdfium2)
- [Indexing runs only when you ask](#indexing-runs-only-when-you-ask)
- [A command line instead of a GUI](#a-command-line-instead-of-a-gui)
- [Evals are versioned and every run is kept](#evals-are-versioned-and-every-run-is-kept)
- [Not built yet, on purpose](#not-built-yet-on-purpose)

## Everything runs on your machine

**Decision.** ostra reads, embeds, stores and searches on the local machine. No text, vector or query leaves it. The only network use is the one-time download of the default model from Hugging Face, and an Ollama server if you choose one, which is usually local too.

**Why.** ostra is for personal files: notes, letters, exports. People will not index those with a tool that sends them somewhere.

**Cost.** The models must be small enough for a laptop, and there is no hosted model to fall back on.

## A small static model is the default

**Decision.** The default model is `potion-multilingual-128m`, a static embedding model that runs inside the ostra process on the CPU through FastEmbed. `mxbai-embed-large` and `bge-m3` on Ollama are the alternatives. ([#4](https://github.com/zabukovecitdev/ostra/pull/4))

**Why.** ostra should index right after installation, with no GPU, no server and no second program to install. A static model looks up and averages token vectors instead of running a transformer, so it embeds a chunk in about a millisecond. It also supports more than 100 languages, which matters for notes that mix Slovene and English.

**Cost.** It finds the right file first less often than the large models. On the `wiki-v1` evals with 510-token chunks:

| Model | Runs in | hit@1 | hit@3 | MRR |
|---|---|---|---|---|
| `mxbai-embed-large` | Ollama | 0.93 | 1.00 | 0.97 |
| `bge-m3` | Ollama | 0.93 | 1.00 | 0.97 |
| `potion-multilingual-128m` | ostra | 0.77 | 0.97 | 0.86 |
| `potion-multilingual-128m`, 128-token chunks | ostra | 0.93 | 0.97 | 0.95 |

Smaller chunks close most of the gap (next section). Anyone who wants the larger models can switch with `ostra init`, and each model keeps its own index.

## 128-token chunks for the default model

**Decision.** `potion-multilingual-128m` cuts files into 128-token chunks. The Ollama models keep 510. ([#29](https://github.com/zabukovecitdev/ostra/pull/29))

**Why.** A static model averages its token vectors, so a long chunk blurs into the average of many topics. Shorter chunks keep one topic each. In the evals, hit@1 rose from 0.77 to 0.93 on `wiki-v1` and from 0.63 to 0.75 on the mixed Slovene-English set. 256 tokens gave 0.87, between the two.

**Cost.** Four times as many chunks and vectors for the same text. With a model this fast and vectors this small, the extra time and disk space are small. A result also shows less context around the match.

## Chunks are cut by the model's own tokenizer

**Decision.** The chunker counts tokens with the tokenizer file of the model, which ships with ostra. Chunk size and overlap are in tokens, not characters.

**Why.** Each model has an input limit in tokens. A character count can overshoot it, and then the model cuts the end of the chunk silently. Counting with the model's own tokenizer makes every chunk fit.

**Cost.** A new model needs its `tokenizer.json` in the package, and some tokenizer files bring their own license.

## SQLite with sqlite-vec is the only store

**Decision.** One SQLite file holds the documents, chunks, vectors and near-duplicate signatures. `sqlite-vec` does the vector search. Versioned SQL migrations change the schema, and a copy of the database is saved before a migration. An earlier Chroma backend and the LangChain dependencies were removed.

**Why.** One file is easy to find, back up and delete, and SQLite needs no server. Chroma ran in a single process and duplicated what SQLite already did, so two backends meant two sets of tests for no gain. A search over a personal folder takes about a millisecond with `sqlite-vec`, so a dedicated vector database is not needed at this size.

**Cost.** `sqlite-vec` searches by brute force, without an approximate index. That is fast for tens of thousands of chunks and gets slower beyond that.

## One index for each model

**Decision.** Each embedding model has its own chunk table and vector table in the same database. The index stores a fingerprint of the model (its name, its dimensions and its document prefix). Every vector carries the ID of its model, and a mismatch stops with an error instead of returning results.

**Why.** Vectors of two models mean nothing to each other. `mxbai-embed-large` and `bge-m3` both have 1024 dimensions, so a check on size alone would let ostra search one model's vectors with the other's queries and return wrong results with no error. Separate indexes also let you switch back to a model without embedding everything again, and let the evals compare models on the same files.

The other options were rejected:

- One vector table for all models with a model column: a `vec0` table has one fixed dimension, so 768 and 1024 cannot share it.
- One model per database, rebuilt in place on a switch: search returns partial results during the rebuild, a switch destroys the old index, and evals need a file for each model.

**Cost.** Disk space for each model you try, and an index you stopped using goes stale. There is no command to drop a model's index yet.

## Chunks are keyed by a digest and saved one at a time

**Decision.** Each chunk is stored under the SHA-256 digest of its text. A run embeds only the chunks whose digest is not stored yet, and commits after each chunk.

**Why.** Embedding is the slow step. A rerun after a change, or after an interrupted run, embeds only what is new and continues where it stopped. One transaction for each document lost the progress of a long document when the run stopped.

**Cost.** While a run is going, a search can see a document that is half saved. Identical text in two files is stored once per file, unless near-duplicate detection skips it.

## Near-duplicates are skipped with MinHash and LSH

**Decision.** Before a new chunk is embedded, ostra compares it with the stored chunks of the other files. When the estimated similarity is 0.85 or more, the chunk is not embedded and not stored, and the run prints it. The comparison uses MinHash signatures of 3-word shingles and an LSH index from `datasketch`. It is on by default. ([#24](https://github.com/zabukovecitdev/ostra/pull/24))

**Why.** Personal folders hold copies: exports of the same page, a note saved twice with a small edit. Exact digests miss copies with small changes, and the copies fill the top results with the same text. LSH finds the candidates without comparing every pair, so the check stays fast as the index grows.

The LSH index itself uses a lower threshold of 0.7. At 0.85 it found only about half of the pairs near 0.85. The lower threshold only adds candidates, and each candidate is still checked against 0.85.

**Cost.** The similarity is an estimate, so a chunk near the threshold can go either way. Each stored chunk also keeps its signature.

## Missing files are removed only after a complete run

**Decision.** `ostra index` removes the chunks of deleted files, of the old paths of moved files, and of folders removed from the settings. It does this only after a run that finished without an error, and only for the files that the run is responsible for. ([#25](https://github.com/zabukovecitdev/ostra/pull/25))

**Why.** Search should not return files that are gone. But an error halfway, a run on one folder, or a disconnected drive must not empty the rest of the index. So a run with `--directory PATH` removes only files under `PATH`, and the files of a configured folder that does not exist are kept.

**Cost.** A moved file is embedded again under its new path.

## PDF text comes from pypdfium2

**Decision.** PDFs are read with `pypdfium2`, page by page. A damaged, password-protected or scanned PDF is skipped with a warning. ([#22](https://github.com/zabukovecitdev/ostra/pull/22))

**Why.** pypdfium2 wraps PDFium, the PDF engine of Chrome. It is BSD and Apache licensed and has wheels for Linux, macOS and Windows. PyMuPDF is AGPL, which does not fit an MIT project. pypdf is slower and weaker on complex layouts, pdfminer and pdfplumber are slow for bulk indexing, and docling pulls in PyTorch and several GB of models.

**Cost.** There is no OCR, so scanned PDFs have no text. Results name the file, not the page.

## Indexing runs only when you ask

**Decision.** There is no background indexer. `ostra index` indexes the current folder or the folders you name and adds them to the config, and `ostra index --all` indexes every configured folder. `ostra init` offers to run it after a change that needs it. The `ostra-daemon` command and its systemd service were removed. ([#6](https://github.com/zabukovecitdev/ostra/pull/6), [#29](https://github.com/zabukovecitdev/ostra/pull/29))

**Why.** The background service worked only on Linux with systemd, and it reported its errors to a log instead of to you. With one way to index, the state of the index is easy to explain, and every error shows in the terminal where it happened.

**Cost.** The index is only as fresh as the last `ostra index`. Watch mode is a possible later addition.

## A command line instead of a GUI

**Decision.** ostra is a command line tool. `ostra search` in a terminal opens a full-screen Textual list of the closest chunks, and prints plain text or JSON when its output is piped. The earlier GUI was removed. ([#2](https://github.com/zabukovecitdev/ostra/pull/2), [#30](https://github.com/zabukovecitdev/ostra/pull/30))

**Why.** The GUI was a second front end to keep in step with the command line, and it needed its own process and its own status file to talk to the indexer. The Textual list gives the part of a GUI that matters for search, reading the matched text and opening the file, inside the terminal.

**Cost.** People who do not use a terminal are not served.

## Evals are versioned and every run is kept

**Decision.** A dataset in `evals/datasets/` never changes after it is used. A run in `evals/runs/` names a dataset and its settings. Every result is saved in its own file, with the git commit, whether the code had uncommitted changes, and the library versions. ([#3](https://github.com/zabukovecitdev/ostra/pull/3), [#9](https://github.com/zabukovecitdev/ostra/pull/9), [#20](https://github.com/zabukovecitdev/ostra/pull/20))

**Why.** A number is only useful when you can tell what produced it. Fixed datasets let runs compare side by side, and the commit in each result shows which code gave which number.

**Cost.** A better dataset means a new dataset and new runs, not an edit of the old one.

## Not built yet, on purpose

These are planned for after v1.0, and the design leaves room for them:

- **Answers that cite their sources (`ostra ask`).** Search returns chunks with their files, which is what an answer needs to cite.
- **Hybrid search with BM25 and Reciprocal Rank Fusion** ([#21](https://github.com/zabukovecitdev/ostra/issues/21)). SQLite FTS5 can sit next to the vector index in the same file.
- **A content-addressed chunk store** that shares vectors between identical text in different files.
- **Watch mode**, which would bring back background indexing in a form that works on every platform.
