# Evals

The evals measure how well the search finds the right document for a question.

```bash
make evals potion-chunk128    # same as: uv run python -m evals.runner potion-chunk128
make evals potion-chunk128 LABEL=new-chunker   # the same, with a label that names what this run tries
make evals                    # every folder of evals/runs, one after the other, then the report
make report                   # the newest result of every run as a table (RESULTS.md) and as CSV (results.csv)
make datasets                 # download the datasets that are not committed (a run also does it on its own)
```

All results are in one place. [RESULTS.md](RESULTS.md) compares all runs, and [results.csv](results.csv) holds the
same rows, one line for each run with plain numbers, for a spreadsheet or a script: a row for each run, with the metrics, the chunk size, the overlap, the
language, the index time and the database size as columns.

A run with the default model `potion-multilingual-128m` needs nothing else: the model downloads on first use. A run with an Ollama model needs Ollama running with that model pulled (`ollama pull mxbai-embed-large`).

## Layout

Datasets and runs are kept apart. A **dataset** is the documents and the questions. A **run** is one set of settings
tried against one dataset, with its results.

```
evals/
  runner.py                     the steps of a run, in order
  dataset.py                    reads the questions of a dataset and hashes it
  download.py                   downloads the datasets that are not committed, such as multihop-rag-v1
  scoring.py                    hit@k, MRR and the totals of each group
  report.py                     the table of all runs in RESULTS.md and results.csv
  code_version.py               records which version of the code ran a run
  RESULTS.md                    the table of all runs (written by make report)
  results.csv                   the same rows as CSV, one line for each run (written by make report)
  results/                      the result of every run of every run folder, one file each (written by the run)
    20261209T104824Z-potion-chunk128-a6a03e40f655-baseline.json
  datasets/
    multihop-rag-v1/            downloaded on first use, not committed
      dataset.json              the source and the language
      tasks.json                the questions
      data/                     the documents to index
  runs/
    potion-chunk128/
      config.json               the dataset name and the settings
      ostra-<model>.db          the database of the last run (written by the run, not committed)
```

**Do not edit a dataset once runs use it.** Runs compare only when they used the same data. To change the documents
or the questions, copy the dataset to a new name (`multihop-rag-v2`) and change the copy. A new dataset starts a new
baseline: run your current best settings on it first, then compare new settings against that.

Every result records a `fingerprint` of its dataset: a SHA-256 hash of `tasks.json` and every document. Two
runs are comparable only when their fingerprints are the same. If they differ, the dataset changed between them.

Every result also records a `system` block: the git commit of the code that ran it. When two runs on the same
dataset score differently, compare their commits to see whether the code changed between them. See
[Which code ran a run](#which-code-ran-a-run).

## Trying a change

Copy a run, change one setting, run it, and compare the rows in the report:

```bash
cp -r evals/runs/potion-chunk128 evals/runs/potion-chunk64
# edit evals/runs/potion-chunk64/config.json: "chunk_size_tokens": 64
make evals potion-chunk64
make report
```

Change one thing per run, so you know what moved the score.

### config.json

| Key | Meaning | Default |
|---|---|---|
| `dataset` | Folder name in `evals/datasets/`. Required | |
| `embedding_model` | `potion-multilingual-128m`, `mxbai-embed-large` or `bge-m3` | `potion-multilingual-128m` |
| `chunk_size_tokens` | Chunk size in tokens | default of the model: 128 for potion, 510 for the Ollama models |
| `chunk_overlap_tokens` | Tokens shared by two neighbor chunks | 50 |
| `search_limit` | Chunks returned by each search. The expected file must be among them to get a rank | 50 |
| `ollama_base_url` | Address of the Ollama server, for the Ollama models | `OLLAMA_BASE_URL`, or `http://localhost:11434` |
| `near_duplicate_detection` | Skip a new chunk that is almost the same as a stored chunk of another document, as `ostra index` does. The result records the setting and the number of skipped chunks | `true` |
| `near_duplicate_threshold` | The lowest estimated similarity that counts as a near-duplicate | 0.85 |
| `chunking_strategy` | How files that are not Markdown are split: `words`, `words-split-long`, `recursive` or `token-windows`. See the README of ostra. The result records it | `words` |
| `binary_search` | Take 20 candidates by the binary quantized vectors, then rerank them by the full vectors, as `ostra search` does. `false` compares each question with every full vector. The result records the setting | `true` |

A run always uses its own `ostra-<model>.db` and its dataset's `data/`, so it never touches your own index, even when
`OSTRA_` environment variables are set.

### tasks.json

A list of tasks. `expected` is the file name in `data/` that holds the answer. When the answer needs several files,
`expected` is a list of them, and the task counts as found at the rank of the best-ranked one. `answer` is not used for scoring yet;
it documents the task and is ready for answer-generation evals later. `group` is optional: tasks with the same
`group` also get a summary of their own in the result.

```json
[
  {
    "id": 1,
    "question": "Which king signed the treaty of Saint-Clair-sur-Epte with Rollo?",
    "expected": "normans.txt",
    "answer": "King Charles III"
  }
]
```

## What a run does

`run_evals` in `runner.py` lists the steps in order, and each step prints one line as it runs:

```
[1/7] Run potion-chunk128: dataset multihop-rag-v1, model potion-multilingual-128m
[2/7] Read 2255 questions
[3/7] Loaded model potion-multilingual-128m
[4/7] Created an empty database evals/runs/potion-chunk128/ostra-potion-multilingual-128m.db
[5/7] Indexed 609 documents in 66.3 s, skipped 14 near-duplicate chunks
[6/7] Asking 2255 questions
      ok   rank= 1 0.011s  first=the-ftx-trial-is-bigger-than-sam-bankman-fried.txt  Who is the individual associated …
      ...
[7/7] Scored: tasks=2255 hit@1=0.44 hit@3=0.72 mrr=0.605 not_found=29
      inference: tasks=816 hit@1=0.35 hit@3=0.63 mrr=0.526 not_found=7
      ...
      Code: 97e7d6f2b8b6 on master
      Saved evals/results/20261209T064428Z-potion-chunk128-97e7d6f2b8b6.json
```

1. **Read the config.** `config.json` of the run folder names the dataset and the settings.
2. **Read the questions.** `tasks.json` of the dataset.
3. **Load the model.** For an Ollama model, first check that the server answers and has the model.
4. **Create an empty database** in the run folder, replacing the one of the last run.
5. **Index** every file in the dataset's `data/`: chunk, embed and store.
6. **Ask the questions.** Each question is embedded and searched. The chunks are grouped by file, so a file that has
   three matching chunks counts once, at the position of its best chunk.
7. **Score and save** the result in a new file in `evals/results/`.

### The result files

Every run writes a new file to `evals/results/`, the one folder for the results of all run folders, and no later run
replaces it. The newest file of a run is its last result, and the report shows only that one. Delete the older files
of a run when you no longer need them. The name tells the result apart from every other one, and the file holds the same name in its `name` field:

```
20261209T064428Z-potion-chunk128-97e7d6f2b8b6-uncommitted-new-chunker.json
└─ start (UTC) ┘ └──── run ────┘ └─ commit ─┘ └─if dirty┘ └─ label ─┘
```

| Part | Meaning |
|---|---|
| start time | When the run started, in UTC. It comes first, so the files sort from the oldest to the newest |
| run | The run folder, so a file still says which settings it used once it is copied elsewhere |
| commit | The first 12 characters of the git commit, or `unknown` when it is not known |
| `uncommitted` | Files that affect the results had uncommitted changes. Treat the result as a draft |
| label | Optional: what this run tries, from `make evals <run> LABEL=new-chunker`. Lowercase words joined by hyphens |

Use a label to tell apart two runs of the same folder on the same commit, for example before and after a change you
have not committed yet. The label is also in the `label` field of the file. Commit the files you want to keep.

`name` and `label` come first. `system` holds the version of the code that ran (see [Which code ran a run](#which-code-ran-a-run)). `dataset` holds the dataset's `name`, `fingerprint`, and its number of `documents` and `tasks`. `config` holds the
settings the run actually used. `indexing` holds the number of `documents`, the `seconds` to embed and store them all,
the skipped `near_duplicate_chunks`, the size of the database in `database_bytes`, the stored `chunks`, the
`over_budget_chunks` with more model tokens than the chunk size, and the `max_chunk_tokens` and `mean_chunk_tokens`.
The runs without a `chunking_strategy` used `words`.

For each task:

| Field | Meaning |
|---|---|
| `seconds` | Time of the search: embedding the question plus the vector search |
| `first_result` | The file of the nearest chunk |
| `first_distance` | Cosine distance of the nearest chunk (0 is the same direction) |
| `expected_rank` | Position of the expected file among the found files, starting at 1. `null` when it is not in the results |
| `top_documents` | The first five files |

The `summary` totals the run:

| Field | Meaning |
|---|---|
| `hit_at_1`, `hit_at_3`, `hit_at_5` | Share of tasks whose expected file is in the first 1, 3 or 5 files |
| `mrr` | Mean reciprocal rank: the mean of 1/rank (0 when not found). 1.0 means every expected file came first |
| `not_found` | Tasks whose expected file was not in the results at all |
| `mean_seconds`, `median_seconds`, `max_seconds` | Search times |

When the tasks have a `group`, `groups` holds the same totals for each group, for example `groups["sl-en"]`.
It is empty when no task has a group.

### Which code ran a run

The `system` block of a result records the version of the code and the machine:

| Field | Meaning |
|---|---|
| `ostra_version` | Version of the ostra package from `pyproject.toml` |
| `commit` | Full git commit hash of the code that ran. This is the real version of the code |
| `branch` | Git branch that was checked out. `HEAD` when no branch was checked out, as in CI |
| `uncommitted_changes` | `true` when the code differed from the commit: a file was edited or added and not committed yet |
| `python`, `platform` | Python version and operating system. Search times depend on them |
| `packages` | Versions of `fastembed`, `ollama`, `sqlite-vec` and `tokenizers`. An upgrade can change the scores |

A commit alone does not say which code ran when there were changes that were not committed yet: two runs on the same
commit can then run different code. `uncommitted_changes` tells you that happened. Only files that can change the
results count as changes: `src/`, the Python files of `evals/`, `pyproject.toml` and `uv.lock`. Editing a run's
`config.json` or adding a result file does not count, because the settings are already in the result.

Treat a run with `uncommitted_changes: true` as a draft. Commit the code, then run again, before you keep the result
as a baseline. The git fields are `null` when the code is not in a git repository or git is not installed.

The report printed after a run shows the same in one line, for example
`Code: f57e2af6260e on master, with uncommitted changes`.

## How big should a dataset be?

For a first eval, **10–20 documents and 30–50 questions** is enough to spot clear problems and compare settings.
The number of questions matters more than the number of documents: with 30 questions one task is 3.3 percentage
points, so a change of one or two tasks between runs is noise. Grow to 100+ questions when you need to tell apart
two settings that are close. Documents on related topics (two universities, two places in California, two
French-history articles) make the eval harder and more realistic, because a wrong file can look right.

If you tune settings against the same questions for a long time, you start tuning for those questions. Once a
dataset has enough questions, keep 20–30% of them in a separate dataset and check it only now and then, to confirm
that a gain is real.

## Dataset multihop-rag-v1 (downloaded)

609 English news articles and 2,255 questions whose answer needs two to four of them. It is too large to commit, so it
is downloaded on first use: `make datasets`, or the first run that names it. Its folder is in `.gitignore`.

The data comes from MultiHop-RAG (Tang and Yang, 2024, <https://arxiv.org/abs/2401.15391>), licensed under the
[Open Data Commons Attribution License (ODC-BY)](https://opendatacommons.org/licenses/by/1-0/). The articles were
published between September and December 2023. `evals/download.py` downloads the two files from
<https://huggingface.co/datasets/yixuantt/MultiHopRAG> at one fixed commit, checks their SHA-256, and converts them:

- Each article becomes a text file named after its title. It starts with the title, the source and the date,
  because many questions name them ("as reported by The Verge").
- Each question lists all the articles that answer it in `expected`. It counts as found at the rank of the
  best-ranked of them, so hit@1 means that at least one of the needed articles came first, not all of them.
- The 301 questions that no article answers are left out.
- Each task keeps its type as its `group`:

| group | Questions | What the question asks | Answer |
|---|---|---|---|
| `inference` | 816 | Who or what fits facts spread over two to four articles | A name |
| `comparison` | 856 | Whether two or three articles from different sources say the same or something different | Yes, no, or one of the names |
| `temporal` | 583 | Whether reporting changed between articles published on different dates | Yes, no, before or after |

Examples:

- **inference**: "Who is the individual associated with the cryptocurrency industry facing a criminal trial on fraud and
  conspiracy charges, as reported by both The Verge and TechCrunch, and is accused by prosecutors of committing fraud
  for personal gain?" (Sam Bankman-Fried; three articles)
- **comparison**: "Does the Sporting News article that discusses Michigan's performance against Penn State without Jim
  Harbaugh suggest a different involvement of Harbaugh during the game compared to the Sporting News article regarding
  the sign-stealing…?" (Yes; two articles)
- **temporal**: "After the report by The Sydney Morning Herald on October 1, 2023, stating the Federal Reserve's stance
  on interest rate decisions, and the subsequent report by Fortune on October 6, 2023, …?" (No; two articles)

Inference questions describe the answer without naming it, so they are the hardest to retrieve. Comparison and
temporal questions name the sources and often the dates and topics, which helps the search.

Many articles cover the same events, so a wrong article often looks right. Indexing takes about a minute with potion,
and much longer with an Ollama model.

## The runs

Every run uses `multihop-rag-v1`, a search limit of 50 chunks and no near-duplicate detection, so that every
article is indexed in full, and changes one thing.
Every run sets `binary_search` explicitly, because its default is on: only the `-binary` runs search by the binary
vectors first.

| Run | Model | Chunk | Overlap | What it tests |
|---|---|---|---|---|
| `potion-chunk128` | potion-multilingual-128m | 128 | 50 | The baseline of potion: its default chunk size and overlap, exact search. Its result is labelled `baseline` |
| `potion-chunk128-overlap0` | potion-multilingual-128m | 128 | 0 | Whether the overlap helps |
| `potion-chunk256` | potion-multilingual-128m | 256 | 50 | Larger chunks |
| `potion-chunk512` | potion-multilingual-128m | 512 | 50 | The largest chunks potion takes |
| `potion-chunk128-binary` | potion-multilingual-128m | 128 | 50 | Binary search: compare with `potion-chunk128` |
| `bge-m3-chunk510` | bge-m3 (Ollama) | 510 | 50 | A larger multilingual model |
| `bge-m3-chunk510-binary` | bge-m3 (Ollama) | 510 | 50 | Binary search: compare with `bge-m3-chunk510` |
| `mxbai-chunk510` | mxbai-embed-large (Ollama) | 510 | 50 | A larger English model |
| `potion-chunk128-words-split-long` | potion-multilingual-128m | 128 | 50 | Chunking: words, with words over the budget cut. Compare with `potion-chunk128` |
| `potion-chunk128-recursive` | potion-multilingual-128m | 128 | 50 | Chunking: LangChain recursive (paragraph, line, space, character) |
| `potion-chunk128-token-windows` | potion-multilingual-128m | 128 | 50 | Chunking: fixed windows of model tokens |
| `potion-chunk512-words-split-long` | potion-multilingual-128m | 512 | 50 | The same three strategies at 512 tokens. Compare with `potion-chunk512` |
| `potion-chunk512-recursive` | potion-multilingual-128m | 512 | 50 | |
| `potion-chunk512-token-windows` | potion-multilingual-128m | 512 | 50 | |

With binary search, the search first takes candidates by the Hamming distance of the binary vectors (one bit per
value, its sign), then reranks them by the cosine distance of the full vectors. It takes at least 20 candidates, or
as many as the search limit, so with a search limit of 50 the binary stage picks the 50 chunks and the rerank only
changes their order. Every index stores both kinds of vectors, so the database is the same size with or without it.

The baseline result carries the label `baseline`, and the report shows it in bold next to the run name. A label
belongs to one result, so run the baseline again with the label: `make evals potion-chunk128 LABEL=baseline`.

Chunk and overlap are in tokens of the model's tokenizer. A token is about three quarters of an English word, so
128 tokens is about 95 words, a short paragraph. The median article has about 1,300 words.

To add another downloaded dataset, add a build function and an entry to `DOWNLOADS` in `evals/download.py`, and its
folder to `.gitignore`.
