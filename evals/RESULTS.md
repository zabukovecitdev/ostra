# Eval results

The newest result of each run in `evals/results`, best MRR first, with the label of the result in bold, such as
**baseline**. Written by `make report`; do not edit by hand.
hit@k is the share of questions whose answer document is among the first k documents found. MRR is the mean
of 1/rank. Chunk and Overlap are in tokens. Search is the median time of one search. See evals/README.md.

| Run | hit@1 | hit@3 | hit@5 | MRR | Not found | Questions | Model | Chunk | Overlap | Near-dup | Binary search | Language | Index time | DB size | Search | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `potion-chunk256` | 0.46 | 0.72 | 0.82 | 0.612 | 44 | 2255 | potion-multilingual-128m | 256 | 50 | off | off | en | 32 s | 21.0 MB | 4.7 ms | `7ec5716c9b72` |
| `potion-chunk128` **baseline** | 0.44 | 0.72 | 0.82 | 0.605 | 27 | 2255 | potion-multilingual-128m | 128 | 50 | off | off | en | 63 s | 41.4 MB | 11.7 ms | `a6a03e40f655` |
| `potion-chunk512` | 0.44 | 0.71 | 0.82 | 0.599 | 54 | 2255 | potion-multilingual-128m | 512 | 50 | off | off | en | 31 s | 17.4 MB | 2.9 ms | `7ec5716c9b72` |
| `potion-chunk128-overlap0` | 0.44 | 0.70 | 0.81 | 0.598 | 29 | 2255 | potion-multilingual-128m | 128 | 0 | off | off | en | 35 s | 26.5 MB | 7.5 ms | `7ec5716c9b72` |
| `potion-chunk128-binary` | 0.43 | 0.69 | 0.79 | 0.588 | 106 | 2255 | potion-multilingual-128m | 128 | 50 | off | on | en | 49 s | 41.4 MB | 7.6 ms | `7ec5716c9b72` |

## multihop-rag-v1 by question type

| Run | inference hit@1 / MRR | comparison hit@1 / MRR | temporal hit@1 / MRR |
|---|---|---|---|
| `potion-chunk256` | 0.41 / 0.563 | 0.48 / 0.634 | 0.49 / 0.646 |
| `potion-chunk128` **baseline** | 0.35 / 0.526 | 0.50 / 0.645 | 0.50 / 0.655 |
| `potion-chunk512` | 0.38 / 0.548 | 0.48 / 0.631 | 0.46 / 0.624 |
| `potion-chunk128-overlap0` | 0.34 / 0.514 | 0.49 / 0.636 | 0.50 / 0.659 |
| `potion-chunk128-binary` | 0.34 / 0.507 | 0.49 / 0.629 | 0.49 / 0.641 |

Not run yet: `bge-m3-chunk510`, `bge-m3-chunk510-binary`, `mxbai-chunk510`.
