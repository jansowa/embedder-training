# t2 (quantized regime, nDCG@10): the static query table trained on the query bank

The released table `phr2-k8-kd-r2-mw020` was credited and trained on the 359 618 queries of kd_v1 (78 % translations of fever, nq and hotpotqa, no native queries). Here the same recipe (queue st1: credit, phrase rows phr2, k8, pool mining, KD, a second pool r2, then the pruning at 0.20) runs on samples of the kitchen's query bank; teacher, document side (`soup-v20-dqf-bias015`) and the 250 000 passages are unchanged. T-v1: `kd-queries-v1`; T-wide: `kd-queries-v1-wide` (a superset). Credit and phrase rows use every query of the arm; each of the two pools samples its own queries (the number per pool is in the table; the trainer keeps a pool in memory, 3.8 kB per row, which caps it on the 15 GB box). The control top-1 is the agreement with the teacher's first passage on the 2 000 held-out rows of the released pool r2 (kd_v1 queries; left out of the queries of every arm). A candidate for the release has to beat `phr2-k8-kd-r2-mw020` on tiny10 and on heldout8 within 16807 postings/query.

| arm | table | queries of the arm | queries per pool | tiny10 | vs `phr2-k8-kd-r2-mw020` | heldout8 | vs `phr2-k8-kd-r2-mw020` | dims/query | postings/query | control top-1 | own validation top-1 | table folder | candidate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| released | `phr2-k8-kd-r2-mw020` | 359 618 (kd_v1) | 120 000 | 60.67 | reference | 39.20 | reference | 75.9 | 9651 |  (unpruned ) | 0.6850 (unpruned) | 16M | released |

