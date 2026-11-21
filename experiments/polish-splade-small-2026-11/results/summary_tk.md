# tk (quantized regime, nDCG@10): the static query table with fewer slots per row

The table of the bank arm T-wide (`wide-q600k-phr2-k8-kd-r2-mw020`, at most 8 slots per row, weights below 0.20 dropped) with only the strongest 6 or 4 slots of every row kept (`distill.static_query prune --top-k`), nothing retrained. Queries are encoded by the table, documents by the frozen full model (`soup-v20-dqf-bias015`). One run each.

| slots per row at most | table | active slots | tiny10 | vs the base | heldout8 | vs the base | dims/query | postings/query |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 (base) | `wide-q600k-phr2-k8-kd-r2-mw020` | 1613678 | 62.91 | reference | 41.69 | reference | 75.9 | 9903 |
| 6 | `wide-q600k-phr2-k8-kd-r2-mw020-k6` | 1369661 | 62.97 | 0.06 | 41.71 | 0.02 | 72.5 | 9607 |
| 4 | `wide-q600k-phr2-k8-kd-r2-mw020-k4` | 971070 | 62.93 | 0.02 | 41.69 | 0.0 | 61.8 | 8552 |
| 3 | `wide-q600k-phr2-k8-kd-r2-mw020-k3` | 739218 | 62.78 | -0.13 | 41.52 | -0.17 | 52.3 | 7540 |
| 2 | `wide-q600k-phr2-k8-kd-r2-mw020-k2` | 496779 | 62.34 | -0.57 | 41.17 | -0.52 | 39.0 | 5628 |

For comparison, the masks of stage tm on the same base: both masks 62.96 / 41.65 at 74.4 dims and 9342 postings per query. No package and no Sentence Transformers module were made.
