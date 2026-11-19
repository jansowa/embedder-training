# a2 (quantized regime, nDCG@10): the ALBERT distillation with the queries of the query bank

The distillation of queue a1 repeated with more texts and nothing else changed: student `models/students/b4-l0125-f1536-hl-r256-w-dqf`, teacher the raw weights of the frozen full model (`models/soup-v20-dqf`), token KL x 0.3 + pooled MSE, one epoch, lr 5e-5, batch 16, 256 tokens, seed 42. Texts: all of kd_v1 (2264676: 1905058 passages + 359618 queries) + the 851610 queries of `kd-queries-v1.jsonl` that kd_v1 does not have (222481 of its 1074091 are in kd_v1), 3116286 texts in all. Arm of the query bank: v1 (NO TABLE ARM OF 0b HAS A RESULT: kd-queries-v1 by default (the base sample; wide is its superset)). Both students are read after the distillation alone, without any ranking round, in their first bias form with at most 410 dims/doc and at most 16807 postings/query (steps of 0.05, then of 0.01 inside the last step).

**Reading:** the new distillation is not better on tiny10 within the limits (-0.13).

| distillation | form within the limits | tiny10 | dims/doc | dims/query | postings/query | tiny10 without a bias shift | dims/doc without a shift |
|---|---|---:|---:|---:|---:|---:|---:|
| new: kd_v1 + bank queries (v1) | `kd-b4-l0125-f1536-hl-r256-w-dqf-full-bank-v1-bias011` | 63.98 | 409.3 | 131.6 | 16548 | 63.91 | 570.2 |
| a1: kd_v1 alone | `kd-b4-l0125-f1536-hl-r256-w-dqf-full-bias011` | 64.11 | 405.3 | 132.1 | 16753 | 64.03 | 554.8 |

Distillation time: new 16660s (a1: 14359s).

## Fidelity to the teacher (512 texts each, the fp32 head path of the trainer)

The new queries of the bank were training texts of the new distillation and are unseen by the one of a1; the kd_v1 texts were training texts of both.

| student, texts | texts | cosine | recall of the teacher dims | Jaccard | L1 rel. error | teacher dims | student dims |
|---|---:|---:|---:|---:|---:|---:|---:|
| new, queries of kd_v1 | 512 | 0.9748 | 0.813 | 0.699 | 0.244 | 108 | 107 |
| a1, queries of kd_v1 | 512 | 0.9722 | 0.804 | 0.691 | 0.258 | 108 | 105 |
| new, passages of kd_v1 | 512 | 0.9595 | 0.800 | 0.655 | 0.316 | 485 | 500 |
| a1, passages of kd_v1 | 512 | 0.9598 | 0.791 | 0.666 | 0.310 | 485 | 477 |
| new, new queries of the bank | 512 | 0.9727 | 0.804 | 0.699 | 0.251 | 96 | 92 |
| a1, new queries of the bank | 512 | 0.9576 | 0.769 | 0.642 | 0.320 | 96 | 93 |

No ranking round, no package and no export were made.
