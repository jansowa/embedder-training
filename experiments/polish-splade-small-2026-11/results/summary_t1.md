# t1 (18.11, quantized regime, nDCG@10): format-2 arms of the static query encoder

Question: can a larger static query encoder (format `static-sparse-query/2`, path B) replace the released table `phr2-k8-kd-r2-mw020` before the presentation of 20.11? Rule of the swap: at least +1.0 on tiny10 over the released table (60.67), confirmed by +0.5 on heldout8 (39.20), at most 16 807 postings per query. Every arm starts from the released table before its pruning (`phr2-k8-kd-r2`, 60.74 / 39.24) and is the query side over the index of the frozen full model `soup-v20-dqf-bias015`. One seed; seed noise on tiny10 is 0.13-0.2.

**Result: no arm passes; the released table stays.** The best arm, the context gate with per-slot gates (`gate32-slot8-kd`), has +0.52 on tiny10 and +0.10 on heldout8 at 79 MB and 16.5 M parameters beyond the table (the table itself: 1.2 M weights, 16 MB). Of the +2.24 that the oracle of weights leaves over the unpruned table it recovers 0.45, a fifth.

| encoder | tiny10 | vs `phr2-k8-kd-r2-mw020` | arguana-pl | heldout8 | dims/query | postings/query | arguana-pl: dims / postings | other tasks: postings | folder | parameters beyond the table | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `phr2-k8-kd-r2-mw020` (released, format 1) | 60.67 | reference | 42.81 | 39.20 | 75.9 | 9651 | 322.3 / 37628 | 6154 | 16M | 0 | weights below 0.20 dropped |
| `phr2-k8-kd-r2-sum` | 58.38 | -2.29 | 41.83 |  | 89.7 | 11764 | 375.9 / 43673 | 7775 | 16M | 0 | B1a: sum instead of maximum over the rows, no training |
| `phr2-k8-kd-r2-replace-kd` | 60.7 | 0.03 | 42.54 |  | 85.5 | 10987 | 362.8 / 42343 | 7067 | 16M | 0 | B2: phrase mode replace, 3 epochs on pool r2 |
| `gate32s-kd` | 60.72 | 0.05 | 42.27 |  | 85.3 | 11238 | 357.1 / 41846 | 7412 | 42M | 6660351 | B3: d = 32; vector stage cosine 0.8935 (4 epochs), then 3 epochs on pool r2 |
| `gate64-kd` | 60.82 | 0.15 | 42.74 |  | 84.9 | 11180 | 355.1 / 41665 | 7369 | 67M | 13167359 | B3: d = 64; vector stage cosine 0.8940 (4 epochs), then 3 epochs on pool r2 |
| `gate32-slot8-kd` | 61.19 | 0.52 | 42.97 | 39.3 | 84.7 | 11168 | 355.4 / 41641 | 7358 | 79M | 16474559 | B3: d = 32 with per-slot gates (projection 8); vector stage cosine 0.9149 (6 epochs), then 3 epochs on pool r2 |
| `phr2-k8-kd-r2-len-kd` | 60.72 | 0.05 | 42.81 |  | 89.7 | 11763 | 375.8 / 43669 | 7775 | 16M | 5 | B4: length multipliers (edges 8,16,32,64), 1 epoch on pool r2, the table frozen |
| `gate32-slot8-kd-top96` | 60.66 | -0.01 | 42.35 |  | 54.7 | 7682 | 96.0 / 11246 | 7237 | 16M | 0 | INVALID (the converter dropped the gates: this is the table of the gated encoder without its gates, cut to top-m): B4: gate32-slot8-kd cut to its 96 heaviest dimensions, no training |
| `gate32-slot8-vec` | 60.93 | 0.26 | 43.12 |  | 86.1 | 11255 | 363.8 / 42539 | 7344 | 79M | 16474559 | B3: d = 32 with per-slot gates (projection 8) after the vector stage alone, no ranking training |
| `gate32-slot8-lq-vec` | 60.79 | 0.12 | 43.50 |  | 85.3 | 11171 | 357.4 / 42147 | 7299 | 79M | 16474559 | P3: slot gates + 2 epochs of the vector stage on kd_v1 queries with 120 000 long passages as queries, no ranking training |
| `gate32-slot8-kd-m96` | 61.12 | 0.45 | 42.24 |  | 54.1 | 7496 | 96.0 / 10702 | 7095 | 79M | 16474559 | P4: gate32-slot8-kd cut to its 96 heaviest dimensions (gates kept: 16474559 parameters beyond the table), no training |

Format 2 (`static-sparse-query/2`), queries over the index of `soup-v20-dqf-bias015`; unpruned released table `phr2-k8-kd-r2` 60.74 / 39.24 at 89.7 dims and 11 764 postings per query; oracle `weights` 62.98 (+2.24 over the unpruned table); full model 65.06 / 43.64. Best arm within 16807 postings/query: `gate32-slot8-kd`.

What the arms say:

- **B1a, B2, B4 (length multipliers), row gates d = 32 / 64:** all within the noise of the released table. Twice the fit of the row gate (every kd_v1 query, 4 epochs instead of 400 000 queries and 2 epochs) moved its cosine to the teacher from 0.8929 to 0.8935; d = 64 reaches 0.8940.
- **Per-slot gates** are the only switch that moves the vector stage (cosine 0.9149) and tiny10 (+0.52: seven tasks of ten up, allegro-faq A +1.88, scifact-pl +1.02). heldout8 does not confirm it (+0.10: mfaq +0.68, fiqa-pl +0.24, poleval-2022 -0.52).
- **The ranking stage** lowers the validation top-1 of the slot-gate encoder (0.7325 -> 0.7270) but adds 0.26 on tiny10 (60.93 after the vector stage alone, 61.19 after it).
- **Long queries (P3):** kd_v1 has 359 618 queries, all short. With 120 000 long passages as queries in the vector stage (`datasets/kd/kd_v1_longq.jsonl`, `scripts/kd_long_queries.py`) arguana-pl moves from 43.12 to 43.50 (the oracle of weights: +6.98 there) and the short tasks lose a little (tiny10 60.79). The pool with long queries was not made: the first mining (250 000 passages, 150 000 queries) was killed by the kernel for memory at 9.2 GB, the second, smaller one was stopped with the queue.
- **top-m 96 (P4)** on the slot-gate encoder: 61.12 at 54.1 dims and 7 496 postings per query (a third fewer postings than without the cut, fewer than the released pruned table) for -0.07 on tiny10; arguana-pl 42.24 (-0.73).
- **Rocchio (P5, `distill.static_diag prf`, held-out rows of pool r2, nothing trained):** feedback lowers the agreement with the teacher at every setting of k = 3, 5, 10, m = 16, 32, 64, beta = 0.1, 0.2, 0.4. Released table: top-1 0.6850 -> 0.6715 at best (k = 10, m = 16, beta = 0.1; tau 0.4233 -> 0.4270); `gate32-slot8-kd`: 0.7270 -> 0.7120. The candidates of a row are the table's first pass, not the gate encoder's own.

**INVALID arms:** `gate32-slot8-kd-top96` (60.66) and `gate32-slot8-kd-top64` (measured, not registered) were converted before the fix below and are the table of the gated encoder WITHOUT its gates; `-m96` is the valid top-m arm.

Code changed with this queue:

- `distill/static_v2.py`: run as `python -m distill.static_v2`, `convert` on a format-2 folder rebuilt the encoder as a plain table (the module's classes were `__main__.*`, the isinstance check on the loaded encoder failed) and dropped gates, multipliers, the phrase mode and the threshold. Fixed; regression test `test_convert_run_as_a_module_keeps_the_gates_of_a_format_2_folder`. Conversions from a format-1 table were not affected.
- `distill/static_v2.py`: switch `vote` (a pooled dimension times 1 + gamma * log of the rows that write it; one learned scalar, identity at 0) with a unit test. Written for P6; **not measured**, the queue was stopped before it.
- `distill/static_diag.py`: command `prf` with two unit tests.

Not run: round 2 with a new pool for the gate, the vote multiplier, the slot gates in other sizes (`queue_t1_r2.sh`, `_r3.sh`, `_p6.sh`, `_p7.sh` were written and not run, or stopped at their start). Files: arms and costs `results/static-soup-v20-dqf-bias015/t1/`, training summaries `results/static-soup-v20-dqf-bias015/static2-*.json`, encoders `models/static2-soup-v20-dqf-bias015/`, queue `queues/queue_t1*.sh` with `t1_common.sh`.
