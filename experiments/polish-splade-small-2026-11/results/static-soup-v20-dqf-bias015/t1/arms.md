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
