# t2 (quantized regime, nDCG@10): the static query table trained on the query bank

The released table `phr2-k8-kd-r2-mw020` was credited and trained on the 359 618 queries of kd_v1 (78 % translations of fever, nq and hotpotqa, no native queries). Here the same recipe (queue st1: credit, phrase rows phr2, k8, pool mining, KD, a second pool r2, then the pruning at 0.20) runs on samples of the kitchen's query bank; teacher, document side (`soup-v20-dqf-bias015`) and the 250 000 passages are unchanged. T-v1: `kd-queries-v1`; T-wide: `kd-queries-v1-wide` (a superset). Credit and phrase rows use every query of the arm; each of the two pools samples its own queries (the number per pool is in the table; the trainer keeps a pool in memory, 3.8 kB per row, which caps it on the 15 GB box). The control top-1 is the agreement with the teacher's first passage on the 2 000 held-out rows of the released pool r2 (kd_v1 queries; left out of the queries of every arm). A candidate for the release has to beat `phr2-k8-kd-r2-mw020` on tiny10 and on heldout8 within 16807 postings/query.

| arm | table | queries of the arm | queries per pool | tiny10 | vs `phr2-k8-kd-r2-mw020` | heldout8 | vs `phr2-k8-kd-r2-mw020` | dims/query | postings/query | control top-1 | own validation top-1 | table folder | candidate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| released | `phr2-k8-kd-r2-mw020` | 359 618 (kd_v1) | 120 000 | 60.67 | reference | 39.20 | reference | 75.9 | 9651 | 0.6790 (unpruned 0.6850) | 0.6850 (unpruned) | 16M | released |
| T-v1 | `v1-q600k-phr2-k8-kd-r2-mw020` | 1072874 | 600000 | 62.94 | 2.27 | 41.58 | 2.38 | 74.1 | 9337 | 0.6650 (unpruned 0.6655) | 0.6205 (unpruned) | 25M | CANDIDATE |
| T-wide | `wide-q600k-phr2-k8-kd-r2-mw020` | 1847256 | 600000 | 62.91 | 2.24 | 41.69 | 2.49 | 75.9 | 9903 | 0.6665 (unpruned 0.6690) | 0.6150 (unpruned) | 25M | CANDIDATE |

## T-v1

Queries: passages=1905058 queries_written=1072874 (bank 1074091 unique of 1074091 lines, no union); kd queries 359618, in the bank 222481 (61.9 %); control queries left out 1217 of 2000; median query 50.0 chars, 2.4 % of 150 chars or more

`v1-q600k-phr2-k8-kd-r2-mw020`: tiny10 62.94 (2.27 against `phr2-k8-kd-r2-mw020`), heldout8 41.58 (2.38), 74.1 dims/query and 9337 postings/query on the cost sample (released 75.9 / 9651), control top-1 0.6650 (released 0.6790); before the pruning: control top-1 0.6655, 84.0 dims/query, 11680 postings/query, own validation top-1 0.6205. Pools of 600000 queries (`cache/static_pools/bank-v1-q600k`, `cache/static_pools/bank-v1-q600k-r2`). Verdict: CANDIDATE; Sentence Transformers module `models/st/soup-v20-dqf-bias015-static-bank-v1-q600k`, agreement check ok; no package was made.

## T-wide

Queries: passages=1905058 queries_written=1847256 (bank 1849044 unique of 1849044 lines, no union); kd queries 359618, in the bank 322485 (89.7 %); control queries left out 1788 of 2000; median query 49.0 chars, 1.4 % of 150 chars or more

`wide-q600k-phr2-k8-kd-r2-mw020`: tiny10 62.91 (2.24 against `phr2-k8-kd-r2-mw020`), heldout8 41.69 (2.49), 75.9 dims/query and 9903 postings/query on the cost sample (released 75.9 / 9651), control top-1 0.6665 (released 0.6790); before the pruning: control top-1 0.6690, 84.9 dims/query, 11514 postings/query, own validation top-1 0.6150. Pools of 600000 queries (`cache/static_pools/bank-wide-q600k`, `cache/static_pools/bank-wide-q600k-r2`). Verdict: CANDIDATE; Sentence Transformers module `models/st/soup-v20-dqf-bias015-static-bank-wide-q600k`, agreement check ok; no package was made.

