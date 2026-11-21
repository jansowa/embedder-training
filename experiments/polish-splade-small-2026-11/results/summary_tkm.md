# tkm (quantized regime, nDCG@10): the slot limit with the masks and the choice of the static query table

All tables derive from `wide-q600k-phr2-k8-kd-r2-mw020` (bank arm T-wide) without any training: the masks of stage tm, the slot limits of stage tk and both together (the masks first, then the strongest k slots of every row). Queries are encoded by the table, documents by the frozen full model (`soup-v20-dqf-bias015`). Sorted by the unrounded mean of tiny10 and heldout8; one run each, so differences of a few hundredths are inside the noise.

**Chosen (the highest mean):** `wide-q600k-phr2-k8-kd-r2-mw020-mask-both-k6`: 63.04 / 41.66 (mean 52.3520) at 71.0 dims and 9046 postings per query. **The cheapest within 0.05 of it:** `wide-q600k-phr2-k8-kd-r2-mw020-k4`: 62.93 / 41.69 (mean 52.3079) at 61.8 dims and 8552 postings per query.

| table | tiny10 | heldout8 | mean | dims/query | postings/query | active slots |
|---|---:|---:|---:|---:|---:|---:|
| `wide-q600k-phr2-k8-kd-r2-mw020-mask-both-k6` | 63.04 | 41.66 | 52.3520 | 71.0 | 9046 | 1346293 |
| `wide-q600k-phr2-k8-kd-r2-mw020-k6` | 62.97 | 41.71 | 52.3399 | 72.5 | 9607 | 1369661 |
| `wide-q600k-phr2-k8-kd-r2-mw020-k4` | 62.93 | 41.69 | 52.3079 | 61.8 | 8552 | 971070 |
| `wide-q600k-phr2-k8-kd-r2-mw020-mask-iso` | 62.94 | 41.68 | 52.3073 | 75.6 | 9883 | 1590312 |
| `wide-q600k-phr2-k8-kd-r2-mw020-mask-eos` | 62.95 | 41.67 | 52.3068 | 74.8 | 9406 | 1613676 |
| `wide-q600k-phr2-k8-kd-r2-mw020-mask-both` | 62.96 | 41.65 | 52.3047 | 74.4 | 9342 | 1590310 |
| `wide-q600k-phr2-k8-kd-r2-mw020` | 62.91 | 41.69 | 52.3005 | 75.9 | 9903 | 1613678 |
| `wide-q600k-phr2-k8-kd-r2-mw020-mask-both-k4` | 62.93 | 41.62 | 52.2733 | 60.4 | 8007 | 954882 |
| `wide-q600k-phr2-k8-kd-r2-mw020-k3` | 62.78 | 41.52 | 52.1480 | 52.3 | 7540 | 739218 |
| `wide-q600k-phr2-k8-kd-r2-mw020-k2` | 62.34 | 41.17 | 51.7598 | 39.0 | 5628 | 496779 |

Released table `phr2-k8-kd-r2-mw020`: 60.67 / 39.20 at 75.9 dims and 9651 postings per query. The benchmark of the chosen table: `summary_tb.md`. No package and no Sentence Transformers module were made.
