# Eval results

The newest result of each run in `evals/results`, best MRR first, with the label of the result in bold, such as
**baseline**. Written by `make report`; do not edit by hand.
hit@k is the share of questions whose answer document is among the first k documents found. MRR is the mean
of 1/rank. Chunk and Overlap are in tokens. Search is the median time of one search. See evals/README.md.

| Run | hit@1 | hit@3 | hit@5 | MRR | Not found | Questions | Model | Chunk | Overlap | Near-dup | Binary search | Language | Index time | DB size | Search | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `mxbai-chunk510` | 0.63 | 0.87 | 0.93 | 0.760 | 12 | 2255 | mxbai-embed-large | 510 | 50 | off | off | en | 388 s | 29.5 MB | 44.1 ms | `281738402eeb` (uncommitted) |
| `bge-m3-chunk510` | 0.61 | 0.85 | 0.92 | 0.745 | 9 | 2255 | bge-m3 | 510 | 50 | off | off | en | 453 s | 30.2 MB | 51.8 ms | `281738402eeb` |
| `bge-m3-chunk510-binary` | 0.61 | 0.85 | 0.92 | 0.744 | 17 | 2255 | bge-m3 | 510 | 50 | off | on | en | 426 s | 30.2 MB | 68.8 ms | `281738402eeb` |
| `potion-chunk256` | 0.46 | 0.72 | 0.82 | 0.612 | 44 | 2255 | potion-multilingual-128m | 256 | 50 | off | off | en | 36 s | 21.4 MB | 5.9 ms | `2527c502419d` |
| `potion-chunk128` | 0.44 | 0.72 | 0.82 | 0.605 | 27 | 2255 | potion-multilingual-128m | 128 | 50 | off | off | en | 50 s | 42.3 MB | 13.1 ms | `2527c502419d` |
| `potion-chunk512` | 0.44 | 0.71 | 0.82 | 0.599 | 54 | 2255 | potion-multilingual-128m | 512 | 50 | off | off | en | 29 s | 17.6 MB | 4.1 ms | `2527c502419d` |
| `potion-chunk128-overlap0` | 0.44 | 0.70 | 0.81 | 0.598 | 29 | 2255 | potion-multilingual-128m | 128 | 0 | off | off | en | 38 s | 27.0 MB | 9.5 ms | `2527c502419d` |
| `potion-chunk128-binary` | 0.43 | 0.69 | 0.79 | 0.588 | 106 | 2255 | potion-multilingual-128m | 128 | 50 | off | on | en | 51 s | 42.3 MB | 8.9 ms | `2527c502419d` |

## multihop-rag-v1 by question type

| Run | inference hit@1 / MRR | comparison hit@1 / MRR | temporal hit@1 / MRR |
|---|---|---|---|
| `mxbai-chunk510` | 0.64 / 0.772 | 0.61 / 0.736 | 0.65 / 0.778 |
| `bge-m3-chunk510` | 0.58 / 0.724 | 0.63 / 0.754 | 0.63 / 0.761 |
| `bge-m3-chunk510-binary` | 0.58 / 0.721 | 0.63 / 0.753 | 0.63 / 0.762 |
| `potion-chunk256` | 0.41 / 0.563 | 0.48 / 0.634 | 0.49 / 0.646 |
| `potion-chunk128` | 0.35 / 0.526 | 0.50 / 0.645 | 0.50 / 0.655 |
| `potion-chunk512` | 0.38 / 0.548 | 0.48 / 0.631 | 0.46 / 0.624 |
| `potion-chunk128-overlap0` | 0.34 / 0.514 | 0.49 / 0.636 | 0.50 / 0.659 |
| `potion-chunk128-binary` | 0.34 / 0.507 | 0.49 / 0.629 | 0.49 / 0.641 |
