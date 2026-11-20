# m (quantized regime, nDCG@10): the 124 M model with negatives mined by itself

Hypothesis: in the 82 M family negatives mined once by the model itself gave +0.3-0.45 on both task sets and +4.5 on trec-covid (67.02 -> 71.48, `summary_v52.md`). The 124 M model never mined its own: the dose3 rows carry negatives chosen by the 82 M model r2v12, and its trec-covid stands at 67-68. Here R-c' after its dose3 round mines the negatives of all 60 385 dose3 rows (rules, pool and teacher of the dose3 build) and the dose3 round is trained again from the same start with the same config (`arm-b1-rc-d3m`), so the arm compares 1:1 with `arm-b1-rc-d3`. Limits of every comparison: 410 dims/doc and 16807 postings/query; forms on the grid of 0.01, written with both bias keys.

## Candidates

| candidate | measured form | tiny10 | heldout8 | trec-covid | mean of 19 tasks | vs the frozen model | mean of 11 tasks (tiny10 + trec-covid) | vs the frozen model | dims/doc | dims/query | postings/query | within the limits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| frozen full model A (82 M) | `soup-v20-dqf-bias015` | 65.06 | 43.64 | 72.48 | 56.435 | reference | 65.738 | reference | 371.4 | 123.0 | 13945 | yes |
| **soup of three arms: arm-b1-rc-d3m + fact20 + faq20** | `soup-b1-3arms-bias010` | 65.66 | 44.09 | 69.42 | 56.775 | +0.340 | 66.002 | +0.263 | 394.0 | 135.8 | 16411 | yes |
| **soup R-c'-d3 + d3m + fact20** | `soup-b1-rcd-d3m-fact20-bias010` | 65.65 | 44.03 | 69.31 | 56.738 | +0.303 | 65.982 | +0.243 | 391.9 | 133.6 | 16199 | yes |
| **round 2: (soup R-c'-d3 + d3m + fact20) + one epoch on dose3, lr 1e-5** | `arm-b1-rc-r2-bias010` | 65.69 | 44.01 | 68.44 | 56.703 | +0.268 | 65.937 | +0.198 | 377.2 | 131.8 | 15539 | yes |
| **the dose3 round of R-c' on negatives mined by R-c' itself** | `arm-b1-rc-d3m-bias010` | 65.69 | 43.92 | 69.11 | 56.703 | +0.268 | 65.997 | +0.258 | 385.0 | 130.3 | 15697 | yes |
| **faq20 arm from the start of R-c' (own negatives)** | `arm-b1-rc-faq20-bias011` | 65.68 | 44.09 | 67.70 | 56.696 | +0.261 | 65.867 | +0.128 | 382.6 | 135.7 | 16255 | yes |
| **R-c' after the dose3 round (negatives of the 82 M miner)** | `arm-b1-rc-d3-bias010` | 65.59 | 44.01 | 68.42 | 56.652 | +0.217 | 65.843 | +0.104 | 389.3 | 132.7 | 16355 | yes |
| fact20 arm from the start of R-c' | `arm-b1-rc-fact20-bias011` | 65.54 | 43.89 | 68.24 | 56.569 | +0.134 | 65.787 | +0.049 | 379.1 | 133.2 | 16007 | yes |
| soup R-c'-d3 + d3m | `soup-b1-rcd-d3m-bias010` | 65.65 | - | 68.92 | - | - | 65.944 | +0.206 | 389.3 | 131.9 | 15939 | yes |
| soup R-c'-d3 + fact20 | `soup2-b1-rcd-fact20-bias010` | 65.58 | - | 68.75 | - | - | 65.865 | +0.126 | 393.0 | 135.0 | 16533 | yes |

Bold = within the limits and at least 0.2 above the frozen model on the 19 tasks. A dash in the 19-task column = no heldout8 (read on tiny10 and trec-covid only). 23 tasks: frozen model 58.799, R-c' 59.009.

## m0: negatives mined by R-c' for the dose3 rows

`datasets/arms/n5-plus-kj-mined-dose3-mrcd.jsonl`: the 60 385 dose3 rows with negatives mined by `models/arm-b1-rc-d3-bias000` (the raw R-c' after its dose3 round, loaded from the copy with both bias keys), tool and rules of the dose3 build (`bridge/splade_mine_and_score.py`: 5 best + 5 random of the miner's top 60, length window 0.5-2.0 of the positive, pools = the passages of the rows and of `datasets/arms/n5-plus-kj-tens400.jsonl`), teacher unchanged (soup-v9b + PolDense-400M x 84.19441654567078). Check before the training (`results/m/control.json`):

- rows 60385 (queries and positives identical to the dose3 rows); negatives new against the old rows: 55.2 % (rows with all 10 new 0.0 %, with none new 0.0 %)
- rows with a negative above a positive: new 11.4 % (6903), old 11.3 % (6826); teacher P(pos) at T=2 median: new 0.851, old 0.855; share above 0.95: new 0.294, old 0.298; median margin new 5.25, old 5.28
- the miner ranks a positive first in 87.6 % of the rows (r2v12 on the new rows of dose3: 86.7 %), the teacher in 89.2 %; positive scores old vs new: median |diff| 0.0030, max 0.2870; median negative length new 752, old 756 chars

## m2: the arm with its own negatives

`arm-b1-rc-d3m`: start `models/arm-b1-rc-s1p4` and config as for `arm-b1-rc-d3` (`b1_rc_d3m_gc.yaml` = `b1_rc_d3_gc.yaml` with the row file and the run directory changed), training time 28929 s (`arm-b1-rc-d3`: 29386 s). Measured form `arm-b1-rc-d3m-bias010`: 65.69 / 43.92 / trec-covid 69.11, mean of the 19 tasks 56.703 at 385.0 dims/doc, 130.3 dims/query, 15697 postings/query. Against R-c' with the negatives of the 82 M miner (`arm-b1-rc-d3-bias010`: 65.59 / 44.01 / 68.42, 56.652): +0.051 on the 19 tasks, +0.69 on trec-covid. The frozen 82 M model: 65.06 / 43.64 / 72.48, 56.435.

## m3: soups

Uniform averages of the raw weights, merged from the copies with both bias keys (`-bias000`); mean head bias of the soups: soup2-b1-rcd-fact20 -1.2750, soup-b1-rcd-d3m -1.2751, soup-b1-rcd-d3m-fact20 -1.2750 (members about -1.27). Each soup was read on tiny10 and trec-covid in its first form within the limits; heldout8 went to the best of them on those 11 tasks: `soup-b1-rcd-d3m-fact20-bias010` 65.65 / 44.03 / trec-covid 69.31, mean of the 19 tasks 56.738 (R-c' 56.652, frozen model 56.435).

## m4: the 23 tasks and the GPU speed

Best 124 M candidate on the 19 tasks: `soup-b1-rcd-d3m-fact20-bias010` 65.65 / 44.03 / trec-covid 69.31, 56.738 (R-c' `arm-b1-rc-d3-bias010` 56.652, frozen model 56.435). 23 tasks of `soup-b1-rcd-d3m-fact20-bias010`: 59.105 (R-c' 59.009, frozen model 58.799).

GPU encoding speed (RTX 3060 Ti, `release.gpu_bench`, fp16 eager; one run after the other in this stage):

`soup-v20-dqf-bias015`:

| variant | warm-up s | graphs (+timed) | q p50 ms | q/s (b64) | passages/s (b16) | passages/s (b32) | speed-up | CUDA MB | cos q | cos p | Jacc p | dims q | dims p | postings q | top10 sym | top10 q-only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16:eager | 16 | 0 (+0) | 3.8 | 2795 | 580 | 577 | 1.00x | 3313 | ref | ref | ref | 84.4 | 334.1 | 8371 | ref | ref |

`soup-b1-rcd-d3m-fact20-bias010`:

| variant | warm-up s | graphs (+timed) | q p50 ms | q/s (b64) | passages/s (b16) | passages/s (b32) | speed-up | CUDA MB | cos q | cos p | Jacc p | dims q | dims p | postings q | top10 sym | top10 q-only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16:eager | 22 | 0 (+0) | 6.3 | 2096 | 430 | 430 | 1.00x | 3397 | ref | ref | ref | 92.5 | 339.1 | 9390 | ref | ref |
No package of the 124 M model was made.

## m5: round 2

W = 1: d3m `arm-b1-rc-d3m-bias010` trec-covid 69.11 and 19 tasks 56.703 against R-c'-d3 `arm-b1-rc-d3-bias010` 68.42 and 56.652 (the rule: a higher mean of the 19 tasks, by any margin).

`arm-b1-rc-r2`: from `models/soup-b1-rcd-d3m-fact20-bias000` (soup R-c'-d3 + d3m + fact20; measured form `soup-b1-rcd-d3m-fact20-bias010`, 19 tasks 56.738) one epoch with lr 1e-5 on the dose3 rows with negatives mined by soup-b1-rcd-d3m-fact20-bias000 (W is true), the rest of the recipe of R-c'-d3; training time 14683 s. Measured form `arm-b1-rc-r2-bias010`: 65.69 / 44.01 / trec-covid 68.44, mean of the 19 tasks 56.703 (-0.035 over its start) at 377.2 dims/doc, 131.8 dims/query, 15539 postings/query. Verdict: closed: the round is not above its start on the 19 tasks.

Check of the rows mined for this round (`results/m/control_r2.json`):

- rows 60385 (queries and positives identical to the old rows); negatives new against the old rows: 54.9 % (rows with all 10 new 0.0 %, with none new 0.0 %) (against the dose3 rows)
- rows with a negative above a positive: new 11.4 % (6903), old 11.3 % (6826); teacher P(pos) at T=2 median: new 0.850, old 0.855; share above 0.95: new 0.293, old 0.298; median margin new 5.25, old 5.28 (against the dose3 rows)
- the miner ranks a positive first in 87.8 % of the rows, the teacher in 89.2 %; positive scores old vs new: median |diff| 0.0030, max 0.2870; median negative length new 754, old 756 chars (against the dose3 rows)
- rows 60385 (queries and positives identical to the old rows); negatives new against the old rows: 37.8 % (rows with all 10 new 0.0 %, with none new 1.0 %) (against the rows of the first own mining)

## m6: the faq20 arm and the soup of three arms

`arm-b1-rc-faq20`: start `models/arm-b1-rc-s1p4` and the recipe of R-c'-d3 on `datasets/arms/n5-plus-kj-mined-dose3-faq20-mrcd.jsonl`: the rows of `datasets/arms/n5-plus-kj-mined-dose3-faq20.jsonl` with negatives mined by `arm-b1-rc-d3-bias000` (W is true); training time 37714 s. Measured form `arm-b1-rc-faq20-bias011`: 65.68 / 44.09 / trec-covid 67.7, mean of the 19 tasks 56.696 at 382.6 dims/doc, 135.7 dims/query, 16255 postings/query.

`soup-b1-3arms` = `arm-b1-rc-d3m` + `arm-b1-rc-fact20` + `arm-b1-rc-faq20` (uniform, merged from the copies with both bias keys; mean head bias -1.2750): `soup-b1-3arms-bias010` 65.66 / 44.09 / trec-covid 69.42, mean of the 19 tasks 56.775 at 394.0 dims/doc, 16411 postings/query (R-c' 56.652, frozen model 56.435). No package of the 124 M model was made.

Check of the FAQ rows mined for this arm (`results/m/control_faq.json`):

- rows 20000 (queries and positives identical to the old rows); negatives new against the old rows: 53.2 % (rows with all 10 new 0.0 %, with none new 0.0 %) (FAQ rows)
- rows with a negative above a positive: new 6.7 % (1344), old 6.7 % (1341); teacher P(pos) at T=2 median: new 0.981, old 0.981; share above 0.95: new 0.649, old 0.651; median margin new 9.41, old 9.41 (FAQ rows)
- the miner ranks a positive first in 88.5 % of the rows, the teacher in 93.3 %; positive scores old vs new: median |diff| 0.0032, max 0.3075; median negative length new 230, old 233 chars (FAQ rows)

## Queue state (m)

```
chain:m_mine_smoke	ok	-	39s
chain:m_mine_full	ok	-	346s
train:arm-b1-rc-d3m	ok	-	28929s
sparsity:arm-b1-rc-d3m	ok	507.6	27s
sparsity:arm-b1-rc-d3m-bias010	ok	385.0	25s
sparsity:arm-b1-rc-d3m-bias005	ok	442.6	26s
regime:quantized:arm-b1-rc-d3m-bias010:tiny10	ok	65.69 10	725s
regime:quantized:arm-b1-rc-d3m-bias010:heldout2_treccovid	ok	69.11 1	1617s
regime:quantized:arm-b1-rc-d3m-bias010:heldout8	ok	43.92 8	2582s
regime:quantized:arm-b1-rc-d3m-bias010:heldout2_czywiesz	ok	87.92 1	851s
regime:quantized:arm-b1-rc-d3m-bias010:heldout2_gpt35wiki	ok	93.2 1	676s
regime:quantized:arm-b1-rc-d3m-bias010:heldout2_quora	ok	80.44 1	880s
regime:quantized:arm-b1-rc-d3m-bias010:heldout2_poquad	ok	19.31 1	1393s
gpu-bench:soup-v20-dqf-bias015	ok	-	79s
gpu-bench:arm-b1-rc-d3m-bias010	ok	-	100s
sparsity:soup2-b1-rcd-fact20	ok	521.8	27s
sparsity:soup2-b1-rcd-fact20-bias010	ok	393.0	26s
sparsity:soup2-b1-rcd-fact20-bias005	ok	453.3	27s
regime:quantized:soup2-b1-rcd-fact20-bias010:tiny10	ok	65.58 10	713s
regime:quantized:soup2-b1-rcd-fact20-bias010:heldout2_treccovid	ok	68.75 1	1638s
sparsity:soup-b1-rcd-d3m	ok	514.2	27s
sparsity:soup-b1-rcd-d3m-bias010	ok	389.3	26s
sparsity:soup-b1-rcd-d3m-bias005	ok	447.9	27s
regime:quantized:soup-b1-rcd-d3m-bias010:tiny10	ok	65.65 10	709s
regime:quantized:soup-b1-rcd-d3m-bias010:heldout2_treccovid	ok	68.92 1	1640s
sparsity:soup-b1-rcd-d3m-fact20	ok	519.0	27s
sparsity:soup-b1-rcd-d3m-fact20-bias010	ok	391.9	26s
sparsity:soup-b1-rcd-d3m-fact20-bias005	ok	451.6	27s
regime:quantized:soup-b1-rcd-d3m-fact20-bias010:tiny10	ok	65.65 10	710s
regime:quantized:soup-b1-rcd-d3m-fact20-bias010:heldout2_treccovid	ok	69.31 1	1641s
regime:quantized:soup-b1-rcd-d3m-fact20-bias010:heldout8	ok	44.03 8	2600s
regime:quantized:soup-b1-rcd-d3m-fact20-bias010:heldout2_czywiesz	ok	88.05 1	839s
regime:quantized:soup-b1-rcd-d3m-fact20-bias010:heldout2_gpt35wiki	ok	93.23 1	684s
regime:quantized:soup-b1-rcd-d3m-fact20-bias010:heldout2_quora	ok	80.58 1	888s
regime:quantized:soup-b1-rcd-d3m-fact20-bias010:heldout2_poquad	ok	19.52 1	1395s
gpu-bench:soup-b1-rcd-d3m-fact20-bias010	ok	-	101s
chain:m_mine_r2	ok	-	368s
train:arm-b1-rc-r2	ok	-	14683s
sparsity:arm-b1-rc-r2	ok	497.5	28s
sparsity:arm-b1-rc-r2-bias010	ok	377.2	26s
sparsity:arm-b1-rc-r2-bias005	ok	433.4	26s
regime:quantized:arm-b1-rc-r2-bias010:tiny10	ok	65.69 10	706s
regime:quantized:arm-b1-rc-r2-bias010:heldout2_treccovid	ok	68.44 1	1617s
regime:quantized:arm-b1-rc-r2-bias010:heldout8	ok	44.01 8	2586s
chain:m_mine_faq	ok	-	489s
train:arm-b1-rc-faq20	ok	-	37714s
sparsity:arm-b1-rc-faq20	ok	522.4	28s
sparsity:arm-b1-rc-faq20-bias010	ok	393.8	27s
sparsity:arm-b1-rc-faq20-bias005	ok	454.2	27s
sparsity:arm-b1-rc-faq20-bias011	ok	382.6	27s
regime:quantized:arm-b1-rc-faq20-bias011:tiny10	ok	65.68 10	715s
regime:quantized:arm-b1-rc-faq20-bias011:heldout2_treccovid	ok	67.7 1	1651s
regime:quantized:arm-b1-rc-faq20-bias011:heldout8	ok	44.09 8	2586s
sparsity:soup-b1-3arms	ok	522.1	27s
sparsity:soup-b1-3arms-bias010	ok	394.0	27s
sparsity:soup-b1-3arms-bias005	ok	454.1	27s
regime:quantized:soup-b1-3arms-bias010:tiny10	ok	65.66 10	716s
regime:quantized:soup-b1-3arms-bias010:heldout2_treccovid	ok	69.42 1	1653s
regime:quantized:soup-b1-3arms-bias010:heldout8	ok	44.09 8	2611s
```
