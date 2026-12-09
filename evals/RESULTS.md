# Eval results

The newest result of each run in `evals/runs`, best MRR first. Written by `make report`; do not edit by hand.
hit@k is the share of questions whose answer document is among the first k documents found. MRR is the mean
of 1/rank. Chunk and Overlap are in tokens. Search is the median time of one search. See evals/README.md.

| Run | hit@1 | hit@3 | hit@5 | MRR | Not found | Questions | Model | Chunk | Overlap | Near-dup | Binary search | Language | Index time | DB size | Search | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `potion-chunk256` | 0.46 | 0.72 | 0.82 | 0.612 | 44 | 2255 | potion-multilingual-128m | 256 | 50 | on | off | en | 36 s | 25.5 MB | 4.8 ms | `97e7d6f2b8b6` |
| `potion-chunk128` | 0.44 | 0.72 | 0.82 | 0.605 | 29 | 2255 | potion-multilingual-128m | 128 | 50 | on | off | en | 47 s | 52.3 MB | 9.7 ms | `68db3bdd1214` |
| `potion-chunk512` | 0.44 | 0.71 | 0.82 | 0.599 | 54 | 2255 | potion-multilingual-128m | 512 | 50 | on | off | en | 30 s | 18.9 MB | 2.8 ms | `97e7d6f2b8b6` |
| `potion-chunk128-overlap0` | 0.44 | 0.70 | 0.81 | 0.598 | 30 | 2255 | potion-multilingual-128m | 128 | 0 | on | off | en | 39 s | 33.0 MB | 7.3 ms | `97e7d6f2b8b6` |
| `potion-chunk128-binary` | 0.43 | 0.69 | 0.79 | 0.588 | 106 | 2255 | potion-multilingual-128m | 128 | 50 | on | on | en | 47 s | 52.3 MB | 6.7 ms | `68db3bdd1214` |

## multihop-rag-v1 by question type

| Run | inference hit@1 / MRR | comparison hit@1 / MRR | temporal hit@1 / MRR |
|---|---|---|---|
| `potion-chunk256` | 0.41 / 0.563 | 0.48 / 0.635 | 0.49 / 0.646 |
| `potion-chunk128` | 0.35 / 0.526 | 0.50 / 0.644 | 0.50 / 0.656 |
| `potion-chunk512` | 0.38 / 0.548 | 0.48 / 0.631 | 0.46 / 0.624 |
| `potion-chunk128-overlap0` | 0.34 / 0.514 | 0.49 / 0.635 | 0.50 / 0.659 |
| `potion-chunk128-binary` | 0.34 / 0.507 | 0.49 / 0.629 | 0.49 / 0.641 |

Not run yet: `bge-m3-chunk510`, `bge-m3-chunk510-binary`, `mxbai-chunk510`.
