## T-wide

Queries: passages=1905058 queries_written=1847256 (bank 1849044 unique of 1849044 lines, no union); kd queries 359618, in the bank 322485 (89.7 %); control queries left out 1788 of 2000; median query 49.0 chars, 1.4 % of 150 chars or more

`wide-q600k-phr2-k8-kd-r2-mw020`: tiny10 62.91 (2.24 against `phr2-k8-kd-r2-mw020`), heldout8 41.69 (2.49), 75.9 dims/query and 9903 postings/query on the cost sample (released 75.9 / 9651), control top-1 0.6665 (released 0.6790); before the pruning: control top-1 0.6690, 84.9 dims/query, 11514 postings/query, own validation top-1 0.6150. Pools of 600000 queries (`cache/static_pools/bank-wide-q600k`, `cache/static_pools/bank-wide-q600k-r2`). Verdict: CANDIDATE; Sentence Transformers module `models/st/soup-v20-dqf-bias015-static-bank-wide-q600k`, agreement check ok; no package was made.
