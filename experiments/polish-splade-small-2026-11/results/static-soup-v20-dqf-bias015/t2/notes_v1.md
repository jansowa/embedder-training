## T-v1

Queries: passages=1905058 queries_written=1072874 (bank 1074091 unique of 1074091 lines, no union); kd queries 359618, in the bank 222481 (61.9 %); control queries left out 1217 of 2000; median query 50.0 chars, 2.4 % of 150 chars or more

`v1-q600k-phr2-k8-kd-r2-mw020`: tiny10 62.94 (2.27 against `phr2-k8-kd-r2-mw020`), heldout8 41.58 (2.38), 74.1 dims/query and 9337 postings/query on the cost sample (released 75.9 / 9651), control top-1 0.6650 (released 0.6790); before the pruning: control top-1 0.6655, 84.0 dims/query, 11680 postings/query, own validation top-1 0.6205. Pools of 600000 queries (`cache/static_pools/bank-v1-q600k`, `cache/static_pools/bank-v1-q600k-r2`). Verdict: CANDIDATE; Sentence Transformers module `models/st/soup-v20-dqf-bias015-static-bank-v1-q600k`, agreement check ok; no package was made.
