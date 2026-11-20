# tb (quantized regime, nDCG@10): the new static query table on the tasks beyond tiny10 and heldout8

Queries from the table, documents from the frozen full model (`soup-v20-dqf-bias015`). Tables: `wide-q600k-phr2-k8-kd-r2-mw020`, `wide-q600k-phr2-k8-kd-r2-mw020-mask-both`. The released table `phr2-k8-kd-r2-mw020` and the full model were measured on the 3060 on tiny10 and heldout8 (the full model also on the five held-out-2 tasks); their other numbers are those of the 5070 run of 18.11 (`BENCHMARK-PIRB-32-2026-11-18.md`), marked 5070.

| set | task | released table | source | `wide-q600k-phr2-k8-kd-r2-mw020` | `wide-q600k-phr2-k8-kd-r2-mw020-mask-both` | vs released | vs released | full model |
|---|---|---:|---|---:|---:|---:|---:|---:|
| tiny10 | maupqa-gpt3-cc | 17.38 | 3060 | 18.51 | 18.54 | 1.13 | 1.16 | 18.89 |
| tiny10 | maupqa-mkqa | 62.59 | 3060 | 63.15 | 63.33 | 0.56 | 0.74 | 65.71 |
| tiny10 | maupqa-poleval2021-pairs | 76.00 | 3060 | 79.77 | 79.69 | 3.77 | 3.69 | 84.07 |
| tiny10 | maupqa-templates | 70.16 | 3060 | 74.39 | 74.43 | 4.23 | 4.26 | 76.72 |
| tiny10 | poleval-2022-test-A-allegro-faq | 71.31 | 3060 | 76.54 | 76.71 | 5.23 | 5.40 | 78.93 |
| tiny10 | poleval-2022-test-B-allegro-faq | 71.64 | 3060 | 72.56 | 72.61 | 0.93 | 0.98 | 75.48 |
| tiny10 | arguana-pl | 42.81 | 3060 | 44.69 | 44.78 | 1.88 | 1.97 | 50.09 |
| tiny10 | nfcorpus-pl | 30.65 | 3060 | 33.01 | 33.05 | 2.35 | 2.40 | 32.76 |
| tiny10 | scifact-pl | 66.12 | 3060 | 67.69 | 67.69 | 1.57 | 1.57 | 68.86 |
| tiny10 | gpt-exams | 98.07 | 3060 | 98.84 | 98.82 | 0.77 | 0.75 | 99.12 |
| heldout8 | maupqa-gpt3.5-cc | 19.13 | 3060 | 20.18 | 20.21 | 1.05 | 1.07 | 20.57 |
| heldout8 | maupqa-multilingual-NLI | 13.64 | 3060 | 14.11 | 14.15 | 0.47 | 0.51 | 14.88 |
| heldout8 | mfaq | 56.01 | 3060 | 62.80 | 62.83 | 6.80 | 6.82 | 63.85 |
| heldout8 | poleval-2022-test-A-legal-questions | 76.67 | 3060 | 81.80 | 81.33 | 5.13 | 4.66 | 84.58 |
| heldout8 | maupqa-wiki-def | 61.20 | 3060 | 63.44 | 63.43 | 2.24 | 2.23 | 68.05 |
| heldout8 | scidocs-pl | 13.54 | 3060 | 13.74 | 13.74 | 0.20 | 0.20 | 14.73 |
| heldout8 | maupqa-1z10 | 45.32 | 3060 | 47.56 | 47.56 | 2.24 | 2.24 | 49.60 |
| heldout8 | fiqa-pl | 28.10 | 3060 | 29.86 | 29.92 | 1.76 | 1.82 | 32.87 |
| heldout2_czywiesz | maupqa-czy-wiesz-v2 | 81.66 | 5070 | 84.81 | 84.82 | 3.15 | 3.16 | 87.76 |
| heldout2_gpt35wiki | maupqa-gpt3.5-wiki | 87.46 | 5070 | 91.41 | 91.46 | 3.95 | 4.00 | 92.95 |
| heldout2_quora | quora-pl | 74.14 | 5070 | 76.81 | 76.69 | 2.67 | 2.55 | 79.84 |
| heldout2_poquad | maupqa-poquad | 16.67 | 5070 | 18.01 | 18.08 | 1.34 | 1.41 | 19.57 |
| heldout2_treccovid | trec-covid-pl | 59.16 | 5070 | 65.27 | 65.16 | 6.11 | 6.00 | 72.48 |
| legalB | poleval-2022-test-B-legal-questions | 76.21 | 5070 | 81.57 | 81.28 | 5.36 | 5.07 | 84.70 |
| mqa | maupqa-mqa | 17.68 | 5070 | 18.77 | 18.77 | 1.09 | 1.09 | 20.02 |

| mean over | tasks | released table | `wide-q600k-phr2-k8-kd-r2-mw020` | `wide-q600k-phr2-k8-kd-r2-mw020-mask-both` | full model |
|---|---:|---:|---:|---:|---:|
| tiny10 + heldout8 | 18 | 51.13 | 53.48 | 53.49 | 55.54 |
| the 23 tasks | 23 | 53.89 | 56.48 | 56.48 | 58.80 |
| all measured here | 25 | 53.33 | 55.97 | 55.96 | 58.28 |

No training, no package. Not measured here: nq-pl, dbpedia-pl, hotpotqa-pl, msmarco-pl and the three wiki-trivia sets (the 5070).
