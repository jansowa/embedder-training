# a3 (quantized regime, nDCG@10): the ranking stages of the ALBERT distilled with the queries of the query bank

The two ranking stages of the released ALBERT repeated from `kd-b4-l0125-f1536-hl-r256-w-dqf-full-bank-v1` (the distillation of a1 with 851 610 queries of the query bank added, queue a2): stage 3 on the n5 + kj rows, then round 2 on the dose3 rows. Configs and row files of the released lineage, only the start model differs. Every model is read in its first bias form on the grid of 0.05 with at most 410 dims/doc and at most 16807 postings/query. asym = the model as the query encoder over the index of the frozen full model (`soup-v20-dqf-bias015`, symmetric 65.06 / 43.64). One seed each; the seed noise of the ranking recipe is 0.13-0.2.

**Reading:** THE ALBERT WITH THE BANK QUERIES IS BETTER on the mean of tiny10 and heldout8 within the limits (53.700 against 53.615, +0.085); the decision belongs to the user; as the query encoder over the full model 54.180 against 54.115 (+0.065).

| model | form | tiny10 | heldout8 | trec-covid | asym tiny10 | asym heldout8 | dims/doc | dims/query | postings/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| with the bank queries, round 2 (a3) | `arm-hl-dqf-bank-s3n5kj-r2d3-bias015` | 64.35 | 43.05 | 67.6 | 64.97 | 43.39 | 400.9 | 138.1 | 16557 |
| released ALBERT, round 2 (a1) | `arm-hl-dqf-full-s3n5kj-r2d3-bias020` | 64.34 | 42.89 | 64.8 | 64.9 | 43.33 | 339.8 | 120.7 | 12725 |
| with the bank queries, stage 3 (a3) | `arm-hl-dqf-bank-s3n5kj-bias015` | 64.24 | - | - | - | - | 324.0 | 127.9 | 13243 |
| released lineage, stage 3 (a1) | `arm-hl-dqf-full-s3n5kj-bias015` | 64.29 | 42.76 | 63.39 | 64.73 | 43.26 | 329.4 |  |  |

After the distillation alone (a2, tiny10 within the limits): with the bank queries 63.98, without 64.11. Training time: stage 3 3369s, round 2 9749s (released lineage: 3175s and 9305s). No package and no export were made.
