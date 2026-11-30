# Evals

The evals measure how well the search finds the right document for a question.

```bash
make evals v1-baseline        # same as: uv run python -m evals.runner v1-baseline
make evals                    # every folder of evals/runs, one after the other
```

A run with the default model `potion-multilingual-128m` needs nothing else: the model downloads on first use. A run with an Ollama model needs Ollama running with that model pulled (`ollama pull mxbai-embed-large`).

## Layout

Datasets and runs are kept apart. A **dataset** is the documents and the questions. A **run** is one set of settings
tried against one dataset, with its results.

```
evals/
  runner.py                     the code that runs a run folder
  code_version.py               records which version of the code ran a run
  datasets/
    wiki-v1/
      tasks.json                the questions
      data/                     the documents to index
  runs/
    v1-baseline/
      config.json               the dataset name and the settings
      ostra.db                  the database of the last run (written by the run, not committed)
      output.json               the results of the last run (written by the run)
      results/                  the results of every run, one file each (written by the run)
        20261126T231245Z-b7d489ac643b.json
```

**Do not edit a dataset once runs use it.** Runs compare only when they used the same data. To change the documents
or the questions, copy the dataset to a new name (`wiki-v2`) and change the copy. A new dataset starts a new
baseline: run your current best settings on it first, then compare new settings against that.

Every `output.json` records a `fingerprint` of its dataset: a SHA-256 hash of `tasks.json` and every document. Two
runs are comparable only when their fingerprints are the same. If they differ, the dataset changed between them.

Every `output.json` also records a `system` block: the git commit of the code that ran it. When two runs on the same
dataset score differently, compare their commits to see whether the code changed between them. See
[Which code ran a run](#which-code-ran-a-run).

## Trying a change

Copy a run, change one setting, run both, and compare their `output.json`:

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
| `near_duplicate_detection` | Skip a new chunk that is almost the same as a stored chunk of another document, as `ostra index` does. `output.json` records the setting and the number of skipped chunks | `true` |
| `near_duplicate_threshold` | The lowest estimated similarity that counts as a near-duplicate | 0.85 |

A run always uses its own `ostra.db` and its dataset's `data/`, so it never touches your own index, even when
`OSTRA_` environment variables are set.

### tasks.json

A list of tasks. `expected` is the file name in `data/` that holds the answer. `answer` is not used for scoring yet;
it documents the task and is ready for answer-generation evals later. `group` is optional: tasks with the same
`group` also get a summary of their own in `output.json`.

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

1. `setup()` deletes the database of the previous run and creates an empty one in the run folder.
2. Every file in the dataset's `data/` is chunked, embedded and stored in that database.
3. Each question is embedded and searched. The chunks are grouped by file, so a file that has three matching
   chunks counts once, at the position of its best chunk.
4. The results go to `output.json` in the run folder and to a file of their own in its `results/` folder, and a short
   report is printed.

### output.json and results/

`output.json` is replaced by every run, so it always holds the last result. Every run also writes the same content to
a file in `results/` that no later run replaces. The name of the file is the start time (UTC), the first 12 characters
of the git commit and, when files that affect the results had uncommitted changes, `-uncommitted`:

| File | Meaning |
|---|---|
| `20261126T231245Z-b7d489ac643b.json` | Run on 26 November 2026 at 23:12:45 UTC, on a clean commit `b7d489ac643b` |
| `20261126T231245Z-b7d489ac643b-uncommitted.json` | The same, but with uncommitted changes. Treat it as a draft |
| `20261126T231245Z-unknown.json` | The commit is not known: not a git repository, or git is not installed |

To compare versions of the code, compare two files of `results/`. Commit the files you want to keep. Two runs that
start in the same second on the same commit replace each other's file.

`system` holds the version of the code that ran (see [Which code ran a run](#which-code-ran-a-run)). `dataset` holds the dataset's `name`, `fingerprint`, and its number of `documents` and `tasks`. `config` holds the
settings the run actually used. `indexing.seconds` is the time to embed and store all documents.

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

The `system` block of `output.json` records the version of the code and the machine:

| Field | Meaning |
|---|---|
| `ostra_version` | Version of the ostra package from `pyproject.toml` |
| `commit` | Full git commit hash of the code that ran. This is the real version of the code |
| `branch` | Git branch that was checked out. `HEAD` when no branch was checked out, as in CI |
| `uncommitted_changes` | `true` when the code differed from the commit: a file was edited or added and not committed yet |
| `uncommitted_changes_hash` | SHA-256 of those changes, `null` when there are none |
| `python`, `platform` | Python version and operating system. Search times depend on them |
| `packages` | Versions of `fastembed`, `ollama`, `sqlite-vec` and `tokenizers`. An upgrade can change the scores |

A commit alone does not say which code ran when there were changes that were not committed yet: two runs on the same
commit can then run different code. `uncommitted_changes` tells you that happened, and `uncommitted_changes_hash`
tells you whether two such runs had the same changes (same hash) or different ones. Only files that can change the
results count as changes: `src/`, `evals/runner.py`, `evals/code_version.py`, `pyproject.toml` and `uv.lock`.
Editing a run's `config.json` or rewriting its `output.json` does not count, because the settings are already in
`output.json`.

Treat a run with `uncommitted_changes: true` as a draft. Commit the code, then run again, before you keep the result
as a baseline. The git fields are `null` when the code is not in a git repository or git is not installed.

The report printed after a run shows the same in one line, for example
`Code: f57e2af6260e on master, uncommitted changes 935b3c404818`.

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
