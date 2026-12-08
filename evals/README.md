# Evals

The evals measure how well the search finds the right document for a question.

```bash
make evals v1-baseline        # same as: uv run python -m evals.runner v1-baseline
make evals v1-baseline LABEL=new-chunker   # the same, with a label that names what this run tries
make evals                    # every folder of evals/runs, one after the other
make datasets                 # download the datasets that are not committed (a run also does it on its own)
```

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
  code_version.py               records which version of the code ran a run
  datasets/
    wiki-v1/
      tasks.json                the questions
      data/                     the documents to index
  runs/
    v1-baseline/
      config.json               the dataset name and the settings
      ostra.db                  the database of the last run (written by the run, not committed)
      results/                  the results of every run, one file each (written by the run)
        20261126T231245Z-v1-baseline-b7d489ac643b.json
```

**Do not edit a dataset once runs use it.** Runs compare only when they used the same data. To change the documents
or the questions, copy the dataset to a new name (`wiki-v2`) and change the copy. A new dataset starts a new
baseline: run your current best settings on it first, then compare new settings against that.

Every result records a `fingerprint` of its dataset: a SHA-256 hash of `tasks.json` and every document. Two
runs are comparable only when their fingerprints are the same. If they differ, the dataset changed between them.

Every result also records a `system` block: the git commit of the code that ran it. When two runs on the same
dataset score differently, compare their commits to see whether the code changed between them. See
[Which code ran a run](#which-code-ran-a-run).

## Trying a change

Copy a run, change one setting, run both, and compare their newest files in `results/`:

```bash
cp -r evals/runs/v1-baseline evals/runs/v1-chunk256
# edit evals/runs/v1-chunk256/config.json: "chunk_size_tokens": 256
make evals v1-chunk256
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

A run always uses its own `ostra.db` and its dataset's `data/`, so it never touches your own index, even when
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
[1/7] Run v4-potion-wiki-v2: dataset wiki-v2, model potion-multilingual-128m
[2/7] Read 30 questions
[3/7] Loaded model potion-multilingual-128m
[4/7] Created an empty database evals/runs/v4-potion-wiki-v2/ostra.db
[5/7] Indexed 16 documents in 3.9 s, skipped 0 near-duplicate chunks
[6/7] Asking 30 questions
      ok   rank= 1 0.002s  first=normans.txt  Which king signed the treaty of Saint-Clair-sur-Epte with Rollo?
      ...
[7/7] Scored: tasks=30 hit@1=0.73 hit@3=0.97 mrr=0.844 not_found=0
      Code: 3ace3fc1e395 on master
      Saved evals/runs/v4-potion-wiki-v2/results/20261129T134611Z-v4-potion-wiki-v2-3ace3fc1e395.json
```

1. **Read the config.** `config.json` of the run folder names the dataset and the settings.
2. **Read the questions.** `tasks.json` of the dataset.
3. **Load the model.** For an Ollama model, first check that the server answers and has the model.
4. **Create an empty database** in the run folder, replacing the one of the last run.
5. **Index** every file in the dataset's `data/`: chunk, embed and store.
6. **Ask the questions.** Each question is embedded and searched. The chunks are grouped by file, so a file that has
   three matching chunks counts once, at the position of its best chunk.
7. **Score and save** the result in a new file in `results/`.

### The result files

Every run writes a new file to `results/`, and no later run replaces it. The newest file is the last result. The
name tells the result apart from every other one, and the file holds the same name in its `name` field:

```
20261206T101500Z-v4-potion-wiki-v2-3ace3fc1e395-uncommitted-new-chunker.json
└─ start (UTC) ─┘ └──── run ──────┘ └─ commit ─┘ └─ if dirty ┘ └─ label ─┘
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

Results written before the steps refactor have no `name` and no `label` field. Their `system` block may hold an
`uncommitted_changes_hash`, and the oldest files have no `system` block at all.

`name` and `label` come first. `system` holds the version of the code that ran (see [Which code ran a run](#which-code-ran-a-run)). `dataset` holds the dataset's `name`, `fingerprint`, and its number of `documents` and `tasks`. `config` holds the
settings the run actually used. `indexing` holds the number of `documents`, the `seconds` to embed and store them all,
and the skipped `near_duplicate_chunks`.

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

## Dataset wiki-v1

15 documents and 30 questions, two per document.

The documents are the passages of 15 English Wikipedia articles as published in the development set of SQuAD 2.0
(Rajpurkar et al., 2018, <https://rajpurkar.github.io/SQuAD-explorer/>). The text is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the authors are the Wikipedia contributors of
each article. The paragraphs of each article are joined into one file. The questions were written for this eval,
based on SQuAD questions, and reworded so that each one makes sense without the article in front of you.

## Dataset wiki-v2

The 15 documents and 30 questions of wiki-v1, plus `ipcc_edited.txt`: a lightly edited copy of `ipcc.txt`. It tests
near-duplicate detection.

The copy has 13 small editorial changes spread over the article, such as a fixed typo ("Depute Secretary" to "Deputy
Secretary"), American spelling, a changed date format and reworded phrases. 31 of about 2,970 words differ. Each of
its 9 chunks has an estimated similarity of 0.90 to 0.98 with a chunk of `ipcc.txt`, so `ostra index` skips all of
them. The name sorts after `ipcc.txt`, so the original is read first and stays in the index. The copy is licensed
under CC BY-SA 4.0, as the original.

Two runs use it with the same settings, and differ only in `near_duplicate_detection`: `v4-potion-wiki-v2` (off) and
`v5-potion-wiki-v2-near-duplicates` (on).

Results of 5 runs each, on one machine:

| Run | Detection | Skipped chunks | hit@1 | hit@3 | MRR | Indexing (median) |
|---|---|---|---|---|---|---|
| `v4-potion-wiki-v2` | off | 0 | 0.7333 | 0.9667 | 0.8437 | 4.0 s |
| `v5-potion-wiki-v2-near-duplicates` | on | 9 | 0.7667 | 0.9667 | 0.8611 | 4.3 s |

With the detection off, `ipcc_edited.txt` is the first result of task 26, and `ipcc.txt` drops to rank 2. With the
detection on, the copy is not in the index, and the scores are the same as the scores of wiki-v1.

## Dataset mixed-sl-en-v1

25 documents and 76 questions in Slovene and English. It tests whether a question finds the right document when the
question and the document use different languages.

The documents are the 15 English documents of wiki-v1 and 10 articles of the Slovene Wikipedia, taken through the
Wikipedia API on 22 November 2026 as plain text, without the reference sections: Blejsko jezero, France Prešeren,
Ivan Cankar, Ljubljana, Maribor, Postojnska jama, Soča, Triglav, Triglavski narodni park and Zgodovina Slovenije.
The text is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the authors are the
Wikipedia contributors of each article. Some Slovene articles are close in topic (Ljubljana and Maribor, Triglav and
the Triglav National Park, Lake Bled and the park, whose office is in Bled), so a wrong file can look right.

Each task has a `group`: the language of the question, then the language of the document.

| group | Questions | Meaning |
|---|---|---|
| `sl-sl` | 20 | A Slovene question about a Slovene article |
| `en-sl` | 11 | An English question about a Slovene article |
| `sl-en` | 15 | A Slovene question about an English article. These are translations of wiki-v1 questions |
| `en-en` | 30 | The 30 questions of wiki-v1, unchanged, so the effect of the extra Slovene documents shows |

The groups are small: in `en-sl` one question is 9 percentage points. Use them to find large gaps, not small ones.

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

| group | Questions | Meaning |
|---|---|---|
| `inference` | 816 | Combine facts from several articles to find a person or thing |
| `comparison` | 856 | Compare what two or three articles say |
| `temporal` | 583 | Compare articles published at different times |

Many articles cover the same events, so a wrong article often looks right. The run `v13-multihop-potion` uses it
with the default model. Indexing takes about a minute with potion, and much longer with an Ollama model.

To add another downloaded dataset, add a build function and an entry to `DOWNLOADS` in `evals/download.py`, and its
folder to `.gitignore`.
