# Eval results

The newest result of each run in `evals/results`, best MRR first, with the label of the result in bold, such as
**baseline**. Written by `make report`; do not edit by hand.
hit@k is the share of questions whose answer document is among the first k documents found. MRR is the mean
of 1/rank. Chunk and Overlap are in tokens. Chunking is how files that are not Markdown are split, and Over
budget counts the stored chunks with more tokens than Chunk. Search is the median time of one search. See
evals/README.md.

| Run | hit@1 | hit@3 | hit@5 | MRR | Not found | Questions | Model | Chunk | Overlap | Chunking | Chunks | Over budget | Near-dup | Binary search | Language | Index time | DB size | Search | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `mxbai-chunk510` **unnormalized** | 0.63 | 0.87 | 0.93 | 0.760 | 12 | 2255 | mxbai-embed-large | 510 | 50 | words | – | – | off | off | en | 373 s | 29.7 MB | 42.7 ms | `52f1427c91b3` (uncommitted) |
| `bge-m3-chunk510-binary` **unnormalized** | 0.61 | 0.85 | 0.92 | 0.744 | 17 | 2255 | bge-m3 | 510 | 50 | words | – | – | off | on | en | 410 s | 30.5 MB | 66.6 ms | `52f1427c91b3` (uncommitted) |
| `bge-m3-chunk510` **both-casefold** | 0.60 | 0.84 | 0.92 | 0.737 | 9 | 2255 | bge-m3 | 510 | 50 | words | – | – | off | off | en | 468 s | 30.5 MB | 51.9 ms | `2d9645c80c41` (uncommitted) |
| `potion-chunk128-recursive` | 0.47 | 0.71 | 0.81 | 0.620 | 24 | 2255 | potion-multilingual-128m | 128 | 50 | recursive | 18969 | 0 | off | off | en | 55 s | 38.2 MB | 10.8 ms | `cc4924063dc7` |
| `potion-chunk256` **unnormalized** | 0.46 | 0.72 | 0.82 | 0.612 | 44 | 2255 | potion-multilingual-128m | 256 | 50 | words | – | – | off | off | en | 21 s | 22.0 MB | 5.2 ms | `52f1427c91b3` (uncommitted) |
| `potion-chunk128-token-windows` | 0.45 | 0.73 | 0.82 | 0.608 | 34 | 2255 | potion-multilingual-128m | 128 | 50 | token-windows | 20198 | 3625 | off | off | en | 35 s | 43.3 MB | 12.6 ms | `cc4924063dc7` |
| `potion-chunk128` **no-casefold** | 0.44 | 0.72 | 0.82 | 0.605 | 27 | 2255 | potion-multilingual-128m | 128 | 50 | words | – | – | off | off | en | 32 s | 43.2 MB | 13.2 ms | `2d9645c80c41` (uncommitted) |
| `potion-chunk128-words-split-long` | 0.44 | 0.72 | 0.82 | 0.605 | 27 | 2255 | potion-multilingual-128m | 128 | 50 | words-split-long | 20196 | 0 | off | off | en | 56 s | 43.2 MB | 12.0 ms | `cc4924063dc7` |
| `potion-chunk512-token-windows` | 0.44 | 0.71 | 0.82 | 0.600 | 52 | 2255 | potion-multilingual-128m | 512 | 50 | token-windows | 3653 | 503 | off | off | en | 19 s | 17.6 MB | 2.3 ms | `cc4924063dc7` |
| `potion-chunk512` **unnormalized** | 0.44 | 0.71 | 0.82 | 0.599 | 54 | 2255 | potion-multilingual-128m | 512 | 50 | words | – | – | off | off | en | 20 s | 17.8 MB | 2.9 ms | `52f1427c91b3` (uncommitted) |
| `potion-chunk512-words-split-long` | 0.44 | 0.71 | 0.82 | 0.599 | 54 | 2255 | potion-multilingual-128m | 512 | 50 | words-split-long | 3653 | 0 | off | off | en | 39 s | 17.5 MB | 2.7 ms | `cc4924063dc7` |
| `potion-chunk128-overlap0` **unnormalized** | 0.44 | 0.70 | 0.81 | 0.598 | 29 | 2255 | potion-multilingual-128m | 128 | 0 | words | – | – | off | off | en | 22 s | 27.7 MB | 7.9 ms | `52f1427c91b3` (uncommitted) |
| `potion-chunk512-recursive` | 0.44 | 0.70 | 0.80 | 0.596 | 47 | 2255 | potion-multilingual-128m | 512 | 50 | recursive | 3763 | 0 | off | off | en | 28 s | 16.5 MB | 2.7 ms | `cc4924063dc7` |
| `potion-chunk128-binary` **unnormalized** | 0.43 | 0.69 | 0.79 | 0.588 | 106 | 2255 | potion-multilingual-128m | 128 | 50 | words | – | – | off | on | en | 26 s | 43.3 MB | 8.0 ms | `52f1427c91b3` (uncommitted) |

## multihop-rag-v1 by question type

| Run | inference hit@1 / MRR | comparison hit@1 / MRR | temporal hit@1 / MRR |
|---|---|---|---|
| `mxbai-chunk510` **unnormalized** | 0.64 / 0.772 | 0.61 / 0.736 | 0.65 / 0.778 |
| `bge-m3-chunk510-binary` **unnormalized** | 0.58 / 0.721 | 0.63 / 0.753 | 0.63 / 0.762 |
| `bge-m3-chunk510` **both-casefold** | 0.57 / 0.719 | 0.61 / 0.738 | 0.63 / 0.760 |
| `potion-chunk128-recursive` | 0.37 / 0.529 | 0.51 / 0.651 | 0.56 / 0.704 |
| `potion-chunk256` **unnormalized** | 0.41 / 0.563 | 0.48 / 0.634 | 0.49 / 0.646 |
| `potion-chunk128-token-windows` | 0.35 / 0.531 | 0.50 / 0.646 | 0.50 / 0.658 |
| `potion-chunk128` **no-casefold** | 0.35 / 0.526 | 0.50 / 0.645 | 0.50 / 0.655 |
| `potion-chunk128-words-split-long` | 0.35 / 0.526 | 0.50 / 0.645 | 0.50 / 0.655 |
| `potion-chunk512-token-windows` | 0.38 / 0.549 | 0.49 / 0.631 | 0.46 / 0.625 |
| `potion-chunk512` **unnormalized** | 0.38 / 0.548 | 0.48 / 0.631 | 0.46 / 0.624 |
| `potion-chunk512-words-split-long` | 0.38 / 0.548 | 0.48 / 0.631 | 0.46 / 0.624 |
| `potion-chunk128-overlap0` **unnormalized** | 0.34 / 0.514 | 0.49 / 0.636 | 0.50 / 0.659 |
| `potion-chunk512-recursive` | 0.39 / 0.553 | 0.48 / 0.629 | 0.44 / 0.609 |
| `potion-chunk128-binary` **unnormalized** | 0.34 / 0.507 | 0.49 / 0.629 | 0.49 / 0.641 |
