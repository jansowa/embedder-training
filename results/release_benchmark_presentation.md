# Wyniki do prezentacji — 19.11.2026

Aktualizacja: 2026-11-19T10:12:01+01:00. Zamrożenie liczb: 19.11 o 18:00.

nDCG@10 w skali 0–100. PIRB public32, quantized, fp16 dokumenty, max_seq_length=512; bez pomiarów wydajności CPU.

| Model | Zadania | Średnia 32 zadań |
|---|---:|---:|
| A | 32/32 | 54.9865 |
| B | 32/32 | 53.8083 |
| C | 32/32 | 49.9722 |

A: soup-v20-dqf-bias015. B: arm-hl-dqf-full-s3n5kj-r2d3-bias020. C: st-soup-v20-dqf-bias015-static-phr2-k8-kd-r2-mw020 nad dokumentami A.

## ALBERT: zakończone duże zadania

| Zadanie | nDCG@10 |
|---|---:|
| arguana-pl | 49.1133 |
| dbpedia-pl | 33.5076 |
| fiqa-pl | 31.2329 |
| gpt-exams | 99.0027 |
| hotpotqa-pl | 64.1560 |
| maupqa-1z10 | 49.0688 |
| maupqa-czy-wiesz-v2 | 86.3684 |
| maupqa-gpt3-cc | 18.6169 |
| maupqa-gpt3.5-cc | 20.3259 |
| maupqa-gpt3.5-wiki | 92.0571 |
| maupqa-mkqa | 64.7486 |
| maupqa-mqa | 19.1454 |
| maupqa-multilingual-NLI | 14.5486 |
| maupqa-poleval2021-pairs | 82.9548 |
| maupqa-poquad | 18.5232 |
| maupqa-templates | 75.8704 |
| maupqa-wiki-def | 66.8268 |
| mfaq | 63.4187 |
| msmarco-pl | 30.5691 |
| nfcorpus-pl | 32.7724 |
| nq-pl | 41.5899 |
| poleval-2022-dev-0-wiki-trivia | 41.6644 |
| poleval-2022-test-A-allegro-faq | 77.7021 |
| poleval-2022-test-A-legal-questions | 82.7399 |
| poleval-2022-test-A-wiki-trivia | 40.4430 |
| poleval-2022-test-B-allegro-faq | 74.2833 |
| poleval-2022-test-B-legal-questions | 82.5616 |
| poleval-2022-test-B-wiki-trivia | 41.0895 |
| quora-pl | 79.2546 |
| scidocs-pl | 14.8626 |
| scifact-pl | 68.2736 |
| trec-covid-pl | 64.5727 |

## Kontrola 3060 → 5070

| Model | Zadanie | 3060 | 5070 | Różnica | Ocena |
|---|---|---:|---:|---:|---|
| A | nfcorpus-pl | 32.76 | 32.7806 | +0.0206 | OK |
| A | scifact-pl | 68.86 | 68.8640 | +0.0040 | OK |
| A | arguana-pl | 50.09 | 49.9758 | -0.1142 | OK |
| B | nfcorpus-pl | 32.78 | 32.7724 | -0.0076 | OK |
| B | scifact-pl | 68.28 | 68.2736 | -0.0064 | OK |
| B | arguana-pl | 49.15 | 49.1133 | -0.0367 | OK |
| C | nfcorpus-pl | 30.65 | 30.6604 | +0.0104 | OK |
| C | scifact-pl | 66.12 | 66.0640 | -0.0560 | OK |
| C | arguana-pl | 42.81 | 42.7692 | -0.0408 | OK |

## Koszt — ta sama próbka

1350 pasaży + 1350 zapytań, seed=42, round(w×100)>0. Skrypt splade_index_cost_asym.py z paczki, bez zmiany biasu. Koszt w FP32 zgodnie z dostarczonym narzędziem.

| Model | Wymiary/dok | Wymiary/zapytanie | Postings/zapytanie |
|---|---:|---:|---:|
| A | 378.54 | 122.98 | 13945.03 |
| B | 346.37 | 120.74 | 12725.13 |
| C | 378.54 | 75.88 | 9650.71 |
| HF | 450.04 | 138.58 | 16414.77 |

Oryginał HF sdadas/polish-splade: rewizja `13649a1c0f141a024673516e2b7166fb3b7495f3`, SHA256 wag `44437ac9a160841865cfe090536f0d2f73f74c39c388e45d164bc06645ac9dbf`.

## Blok 2

W: spełniony według zweryfikowanego README (56,703 > 56,652). Plan: długi etap MS MARCO, od arm-b1-rc-s1p4; najpierw profil i smoke kopania. Nie uruchamiać wariantu dziewięciu benchmarków kandydata 124M.
