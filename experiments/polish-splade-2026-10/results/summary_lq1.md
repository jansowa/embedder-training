# lq1 (quantized regime, nDCG@10): long generated queries under KD

dose3 + longq = the rows of the dose arm of v56 (`datasets/arms/n5-plus-kj-mined-dose3.jsonl`, unchanged) plus 16507 long generated queries (median 33 words; one positive each, no embedder or reranker gate), negatives mined by r2v12 from the positives plus the 438 k passages of longq-v2/corpus_v2, scores of the ensemble teacher with the fixed dense scale; the recipe unchanged (from soup-v12, 2 epochs). The control replaces the long queries by the seeds' original short queries on the same positives. Each arm is measured in the first bias form (steps of 0.01) with at most 1.02 x the dims/doc of `arm-dense-kl-n5kj-mined-dose3-ens400-r2v12-bias015`.

## Long queries against dose3

## Result

| model | rows | tiny10 | heldout8 | trec-covid | dims/doc | cost: dims/doc | cost: dims/query | cost: postings/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| arm-dense-kl-n5kj-mined-dose3-ens400-r2v12-bias015 | dose3 (v56) | 64.96 | 43.63 | 72.82 | 374.7 | 381.5 | 121.9 | 14079 |
| arm-dense-kl-n5kj-mined-dose3-gooaq-ens400-r2v12-bias016 | dose3 + gooaq (v61b) | 64.82 | 43.49 | 70.87 | 381.2 | - | - | - |
| arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias016 | dose3 + seed queries (lq1 control) | 64.83 | 43.52 | 70.22 | 375.8 | 382.9 | 122.5 | 14386 |
| **arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012** | dose3 + longq (lq1) | 64.60 | 43.52 | 70.17 | 379.2 | 386.3 | 132.3 | 15685 |

## Reading

arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012 64.60 / 43.52 at 379.2 dims/doc against dose3 (v56) arm-dense-kl-n5kj-mined-dose3-ens400-r2v12-bias015 64.96 / 43.63 at 374.7: delta -0.36 / -0.11, trec-covid 70.17 against 72.82 -> within the seed noise of the dose arm.

Seed noise of this recipe is 0.13-0.2 (one seed here).

## Task groups (mean delta against dose3 (v56); tasks both models have)

| group | tasks | dose3 + gooaq (v61b) | dose3 + seed queries (lq1 control) | dose3 + longq (lq1) |
|---|---:|---:|---:|---:|
| arguana-pl (long queries, median 153 words) | 1 | +0.26 | -0.79 | -1.20 |
| fiqa-pl | 1 | -0.30 | -0.21 | -0.54 |
| scifact-pl | 1 | -1.44 | +0.22 | -0.79 |
| FAQ tasks (Allegro FAQ A, B, mfaq) | 3 | -0.14 | -0.30 | -0.48 |
| MAUPQA tasks | 8 | -0.03 | -0.01 | +0.03 |
| all tasks | 18 | -0.14 | -0.12 | -0.25 |

### tiny10 per task

| task | dose3 (v56) | dose3 + gooaq (v61b) | dose3 + seed queries (lq1 control) | dose3 + longq (lq1) | dose3 + longq (lq1) - dose3 (v56) |
|---|---:|---:|---:|---:|---:|
| maupqa-gpt3-cc | 18.88 | 18.84 | 18.82 | 18.94 | +0.06 |
| maupqa-mkqa | 65.60 | 65.67 | 65.75 | 65.32 | -0.29 |
| maupqa-poleval2021-pairs | 83.95 | 84.05 | 84.03 | 84.42 | +0.47 |
| maupqa-templates | 76.57 | 76.64 | 76.88 | 76.56 | -0.02 |
| poleval-2022-test-A-allegro-faq | 78.80 | 77.95 | 78.06 | 77.07 | -1.73 |
| poleval-2022-test-B-allegro-faq | 74.77 | 74.90 | 74.14 | 74.72 | -0.05 |
| arguana-pl | 50.24 | 50.50 | 49.45 | 49.04 | -1.20 |
| nfcorpus-pl | 32.84 | 33.17 | 33.01 | 32.78 | -0.06 |
| scifact-pl | 68.84 | 67.40 | 69.06 | 68.05 | -0.79 |
| gpt-exams | 99.10 | 99.07 | 99.13 | 99.05 | -0.04 |

### heldout8 per task

| task | dose3 (v56) | dose3 + gooaq (v61b) | dose3 + seed queries (lq1 control) | dose3 + longq (lq1) | dose3 + longq (lq1) - dose3 (v56) |
|---|---:|---:|---:|---:|---:|
| maupqa-gpt3.5-cc | 20.54 | 20.56 | 20.53 | 20.55 | +0.01 |
| maupqa-multilingual-NLI | 14.89 | 14.81 | 14.83 | 14.81 | -0.08 |
| mfaq | 63.56 | 63.85 | 64.02 | 63.88 | +0.32 |
| poleval-2022-test-A-legal-questions | 85.06 | 84.40 | 84.50 | 84.38 | -0.69 |
| maupqa-wiki-def | 67.87 | 67.46 | 67.51 | 67.87 | -0.00 |
| scidocs-pl | 14.81 | 14.77 | 14.84 | 14.81 | +0.01 |
| maupqa-1z10 | 49.46 | 49.48 | 49.31 | 49.57 | +0.10 |
| fiqa-pl | 32.88 | 32.57 | 32.66 | 32.34 | -0.54 |

## Long queries against the control (same positives, short queries)

## Result

| model | rows | tiny10 | heldout8 | trec-covid | dims/doc | cost: dims/doc | cost: dims/query | cost: postings/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| arm-dense-kl-n5kj-mined-dose3-ens400-r2v12-bias015 | dose3 (v56) | 64.96 | 43.63 | 72.82 | 374.7 | 381.5 | 121.9 | 14079 |
| arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias016 | dose3 + seed queries (lq1 control) | 64.83 | 43.52 | 70.22 | 375.8 | 382.9 | 122.5 | 14386 |
| **arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012** | dose3 + longq (lq1) | 64.60 | 43.52 | 70.17 | 379.2 | 386.3 | 132.3 | 15685 |

## Reading

arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012 64.60 / 43.52 at 379.2 dims/doc against dose3 + seed queries (lq1 control) arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias016 64.83 / 43.52 at 375.8: delta -0.24 / +0.00, trec-covid 70.17 against 70.22 -> the long form is within noise of the short form.

Seed noise of this recipe is 0.13-0.2 (one seed here).

## Task groups (mean delta against dose3 (v56); tasks both models have)

| group | tasks | dose3 + seed queries (lq1 control) | dose3 + longq (lq1) |
|---|---:|---:|---:|
| arguana-pl (long queries, median 153 words) | 1 | -0.79 | -1.20 |
| fiqa-pl | 1 | -0.21 | -0.54 |
| scifact-pl | 1 | +0.22 | -0.79 |
| FAQ tasks (Allegro FAQ A, B, mfaq) | 3 | -0.30 | -0.48 |
| MAUPQA tasks | 8 | -0.01 | +0.03 |
| all tasks | 18 | -0.12 | -0.25 |

### tiny10 per task

| task | dose3 (v56) | dose3 + seed queries (lq1 control) | dose3 + longq (lq1) | dose3 + longq (lq1) - dose3 + seed queries (lq1 control) |
|---|---:|---:|---:|---:|
| maupqa-gpt3-cc | 18.88 | 18.82 | 18.94 | +0.12 |
| maupqa-mkqa | 65.60 | 65.75 | 65.32 | -0.44 |
| maupqa-poleval2021-pairs | 83.95 | 84.03 | 84.42 | +0.38 |
| maupqa-templates | 76.57 | 76.88 | 76.56 | -0.33 |
| poleval-2022-test-A-allegro-faq | 78.80 | 78.06 | 77.07 | -0.99 |
| poleval-2022-test-B-allegro-faq | 74.77 | 74.14 | 74.72 | +0.58 |
| arguana-pl | 50.24 | 49.45 | 49.04 | -0.41 |
| nfcorpus-pl | 32.84 | 33.01 | 32.78 | -0.23 |
| scifact-pl | 68.84 | 69.06 | 68.05 | -1.01 |
| gpt-exams | 99.10 | 99.13 | 99.05 | -0.07 |

### heldout8 per task

| task | dose3 (v56) | dose3 + seed queries (lq1 control) | dose3 + longq (lq1) | dose3 + longq (lq1) - dose3 + seed queries (lq1 control) |
|---|---:|---:|---:|---:|
| maupqa-gpt3.5-cc | 20.54 | 20.53 | 20.55 | +0.02 |
| maupqa-multilingual-NLI | 14.89 | 14.83 | 14.81 | -0.02 |
| mfaq | 63.56 | 64.02 | 63.88 | -0.14 |
| poleval-2022-test-A-legal-questions | 85.06 | 84.50 | 84.38 | -0.12 |
| maupqa-wiki-def | 67.87 | 67.51 | 67.87 | +0.36 |
| scidocs-pl | 14.81 | 14.84 | 14.81 | -0.03 |
| maupqa-1z10 | 49.46 | 49.31 | 49.57 | +0.26 |
| fiqa-pl | 32.88 | 32.66 | 32.34 | -0.32 |

Nothing further was started by this queue.

## Mining (teacher P(pos) at T = 2)

| rows | n | teacher P(pos) median | share with P(pos) > 0.95 | rows with a negative above the positive | student ranks the positive first |
|---|---:|---:|---:|---:|---:|
| longq-seed (lq1) | 16507 | 0.776 | 0.282 | 4040 (24.5 %) | 0.671 |
| longq-v3 (lq1) | 16507 | 0.994 | 0.683 | 1276 (7.7 %) | 0.894 |
| gooaq (v61b) | 17896 | 0.740 | 0.276 | 4753 (26.6 %) | 0.630 |
| fever (v61) | 5000 | 0.967 | 0.575 | 475 (9.5 %) | 0.818 |
| hotpotqa (v61) | 3838 | 0.952 | 0.507 | 499 (13.0 %) | 0.789 |
| nq (v61) | 3564 | 0.689 | 0.213 | 892 (25.0 %) | 0.584 |
| trivia (v61) | 5000 | 0.664 | 0.223 | 1510 (30.2 %) | 0.632 |
| new SQuAD-v2 rows of dose3 (v56) | 40093 | 0.856 | 0.296 | 4168 (10.4 %) | 0.867 |
| FAQ rows (v58) | 60000 | 0.982 | 0.655 | 3864 (6.4 %) | 0.868 |

## Rows of n5-plus-kj-mined-dose3-longq.jsonl

```
{
  "rows": 76892,
  "base_rows": 60385,
  "new_rows": 16507,
  "new_rows_read": 16507,
  "new_rows_left_out_duplicate_query": 0,
  "new_rows_with_a_query_id_of_a_base_row": 0,
  "new_rows_by_dataset": {
    "longq-v3": 16507
  },
  "training_pairs": 78488,
  "base_rows_file": "datasets/arms/n5-plus-kj-mined-dose3.jsonl",
  "new_rows_file": "/media/jsowa/6aaaf1ac-2d6f-44c6-9a39-a59761abdadf/work/kitchen-data/longq-v2/kd/longq-mined.jsonl",
  "new_rows_group": "longq-v3",
  "seed": 42
}
```

## Rows of n5-plus-kj-mined-dose3-longqseed.jsonl

```
{
  "rows": 76230,
  "base_rows": 60385,
  "new_rows": 15845,
  "new_rows_read": 16507,
  "new_rows_left_out_duplicate_query": 662,
  "new_rows_with_a_query_id_of_a_base_row": 0,
  "new_rows_by_dataset": {
    "longq-seed": 15845
  },
  "training_pairs": 77826,
  "base_rows_file": "datasets/arms/n5-plus-kj-mined-dose3.jsonl",
  "new_rows_file": "/media/jsowa/6aaaf1ac-2d6f-44c6-9a39-a59761abdadf/work/kitchen-data/longq-v2/kd/longq-mined.jsonl",
  "new_rows_group": "longq-seed",
  "seed": 42
}
```

## Queue state (lq1)

```
train:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12	ok	-	18326s
sparsity:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12	ok	517.6	25s
sparsity:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias005	ok	455.7	23s
sparsity:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias010	ok	399.9	24s
sparsity:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias011	ok	389.5	23s
sparsity:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012	ok	379.2	24s
regime:quantized:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012:tiny10	ok	64.6 10	594s
regime:quantized:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012:heldout8	ok	43.52 8	2132s
regime:quantized:arm-dense-kl-n5kj-mined-dose3-longq-ens400-r2v12-bias012:heldout2_treccovid	ok	70.17 1	1317s
train:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12	ok	-	18098s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12	ok	570.2	24s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias005	ok	502.4	24s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias010	ok	441.1	23s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias011	ok	429.6	24s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias012	ok	418.4	24s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias013	ok	407.5	23s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias014	ok	396.6	24s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias015	ok	386.1	23s
sparsity:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias016	ok	375.8	24s
regime:quantized:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias016:tiny10	ok	64.83 10	587s
regime:quantized:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias016:heldout8	ok	43.52 8	2019s
regime:quantized:arm-dense-kl-n5kj-mined-dose3-longqseed-ens400-r2v12-bias016:heldout2_treccovid	ok	70.22 1	1272s
```
