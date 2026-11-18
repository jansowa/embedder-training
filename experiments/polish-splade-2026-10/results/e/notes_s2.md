## s2 (E2): the ALBERT with R-c' in the teacher

`arm-hl-dqf-full-s3n5kj-r2d3-r3rcd`: from the raw released ALBERT (`arm-hl-dqf-full-s3n5kj-r2d3`) one more round on the rows of the dose arm with the teacher of E1 (`datasets/arms/n5-plus-kj-mined-dose3-tensrcd.jsonl`), the recipe of round r2d3 unchanged (2 epochs, lr 2e-5); training time 9834 s. `soup-hl-dqf-r2d3-r3rcd` = the uniform average of the raw weights of r2d3 and the new round.

| candidate | measured form | tiny10 | heldout8 | trec-covid | mean of 19 tasks | vs the released ALBERT | mean of 11 tasks (tiny10 + trec-covid) | vs the released ALBERT | dims/doc | dims/query | postings/query | within the limits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| released ALBERT B (50 M) | `arm-hl-dqf-full-s3n5kj-r2d3-bias020` | 64.34 | 42.89 | 64.80 | 55.334 | reference | 64.382 | reference | 339.8 | 120.7 | 12725 | yes |
| soup r2d3 + new round | `soup-hl-dqf-r2d3-r3rcd-bias020` | 64.38 | 42.92 | 64.09 | 55.330 | -0.004 | 64.354 | -0.028 | 342.7 | 123.1 | 12999 | yes |
| new round: dose3 rows, teacher R-c' + PolDense | `arm-hl-dqf-full-s3n5kj-r2d3-r3rcd-bias020` | 64.43 | - | 62.97 | - | - | 64.298 | -0.084 | 345.5 | 125.7 | 13379 | yes |

The released ALBERT is in the form it was released in (bias020); the candidates are in their first form within the limits on the same grid of 0.05 (bias015 of the new round has 421.1 dims/doc).

**Gate for B** (>= +0.2 over the released ALBERT on the 19 tasks within the limits, and not more than 0.05 below it over the index of A): the soup has 55.330 against 55.334 -> **does not pass**. Neither candidate is above the released model on the 11 tasks; the new round loses 1.8 points of trec-covid, as the new arm of E1 did. The stage was cut short on 18.11 at the user's decision (the time went to the static table): heldout8 was measured for the soup only (it was already running), the candidates were not measured as query encoders over the index of A.

How this stage ran: `queue_e_s2.sh` exports the small series as EXP_ROOT but inherits RESULTS_ROOT and REGIMES_ROOT from its driver, so the results of the candidates are in the main series (`experiments/polish-splade-2026-10/results-regimes/quantized/`) and the stage read no reference values of the released ALBERT (its own gate line would have said "does not pass" whatever the result). The reference row above is from the small series (`experiments/polish-splade-small-2026-11/results-regimes/quantized/arm-hl-dqf-full-s3n5kj-r2d3-bias020`); the gate was computed by hand. The stage script was stopped after the trec-covid of the soup and wrote no notes; this file is written by hand.
