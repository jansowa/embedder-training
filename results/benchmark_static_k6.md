# Benchmark static K6

Aktualizacja: 2026-11-22T04:09:47+01:00

Dokumenty: soup-v20-dqf-bias015 (82M), zgodność wydania potwierdzona przez użytkownika.
Tablica: `/mnt/d/work/enkoder-statyczny-v2/transfer-5070-20261121-static-k6/static/wide-q600k-phr2-k8-kd-r2-mw020-mask-both-k6`.

| Zadanie | Nowa tablica | Źródło nowej | Stara C | Pełny 82M |
|---|---:|---|---:|---:|
| maupqa-gpt3-cc | 18.5600 | 3060 | 17.38 | 18.89 |
| maupqa-mkqa | 63.4100 | 3060 | 62.59 | 65.71 |
| maupqa-poleval2021-pairs | 79.9200 | 3060 | 76.00 | 84.07 |
| maupqa-templates | 74.4400 | 3060 | 70.16 | 76.72 |
| poleval-2022-test-A-allegro-faq | 76.9900 | 3060 | 71.31 | 78.93 |
| poleval-2022-test-B-allegro-faq | 72.8100 | 3060 | 71.64 | 75.48 |
| arguana-pl | 44.6900 | 3060 | 42.81 | 50.09 |
| nfcorpus-pl | 33.1200 | 3060 | 30.65 | 32.76 |
| scifact-pl | 67.6600 | 3060 | 66.12 | 68.86 |
| gpt-exams | 98.8300 | 3060 | 98.07 | 99.12 |
| maupqa-gpt3.5-cc | 20.2100 | 3060 | 19.13 | 20.57 |
| maupqa-multilingual-NLI | 14.1600 | 3060 | 13.64 | 14.88 |
| mfaq | 62.8600 | 3060 | 56.01 | 63.85 |
| poleval-2022-test-A-legal-questions | 81.4700 | 3060 | 76.67 | 84.58 |
| maupqa-wiki-def | 63.4300 | 3060 | 61.20 | 68.05 |
| scidocs-pl | 13.7400 | 3060 | 13.54 | 14.73 |
| maupqa-1z10 | 47.5600 | 3060 | 45.32 | 49.60 |
| fiqa-pl | 29.8500 | 3060 | 28.10 | 32.87 |
| maupqa-czy-wiesz-v2 | 84.8800 | 3060 | 81.66 | 87.76 |
| maupqa-gpt3.5-wiki | 91.4900 | 3060 | 87.46 | 92.95 |
| quora-pl | 76.7000 | 3060 | 74.14 | 79.84 |
| maupqa-poquad | 18.1000 | 3060 | 16.67 | 19.57 |
| trec-covid-pl | 65.2100 | 3060 | 59.16 | 72.48 |
| poleval-2022-test-B-legal-questions | 81.1900 | 3060 | 76.21 | 84.70 |
| maupqa-mqa | 18.7600 | 3060 | 17.68 | 20.02 |
| poleval-2022-dev-0-wiki-trivia | 38.5298 | 5070 | 36.21 | 43.73 |
| poleval-2022-test-A-wiki-trivia | 36.9357 | 5070 | 35.02 | 41.81 |
| poleval-2022-test-B-wiki-trivia | 37.5712 | 5070 | 34.80 | 42.93 |
| hotpotqa-pl | 62.5859 | 5070 | 62.34 | 64.79 |
| msmarco-pl | 28.7357 | 5070 | 27.35 | 32.07 |
| nq-pl | 39.2477 | 5070 | 38.26 | 43.17 |
| dbpedia-pl | 32.2934 | 5070 | 31.91 | 34.62 |

Średnia 32: nowa **52.3731**, stara C **49,98**, pełny 82M **55,01**.

Koszt z 3060 (bez ponownego pomiaru): nowa 71,0 wym./zapytanie i 9046 postings/zapytanie; stara 75,9 i 9651.

SHA256 tablicy: `1c78988160110973f9c786593bf8f9f7a30ee5d725fb12b665c8a0fb85ebd63f`.
SHA256 modelu 82M: `f54097ea44e47c0d56e060b9b48fa96f789b419a5012996d7602c22ae5ee3e4e`.

Kontrola zgodności (tolerancja 0,3 pkt):
- maupqa-mqa: 18.76197547735603; oczekiwano 18.76; różnica 0.0019754773560300976.
- poleval-2022-test-B-legal-questions: 81.20515506848673; oczekiwano 81.19; różnica 0.015155068486734535.

Dane wykonania:
```json
{
  "started": "2026-11-21T08:00:50+01:00",
  "scores": {
    "maupqa-mqa": 18.76197547735603,
    "poleval-2022-test-B-legal-questions": 81.20515506848673,
    "nq-pl": 39.24766466877671,
    "dbpedia-pl": 32.29344541106494,
    "hotpotqa-pl": 62.585883123146836,
    "poleval-2022-dev-0-wiki-trivia": 38.52976453374129,
    "poleval-2022-test-A-wiki-trivia": 36.9357004970713,
    "poleval-2022-test-B-wiki-trivia": 37.571181867727866,
    "msmarco-pl": 28.735656188151932
  },
  "skipped": {},
  "errors": {},
  "model_sha256": "f54097ea44e47c0d56e060b9b48fa96f789b419a5012996d7602c22ae5ee3e4e",
  "table_sha256": "1c78988160110973f9c786593bf8f9f7a30ee5d725fb12b665c8a0fb85ebd63f",
  "checkpoint": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/dose3/train/checkpoint-3000",
  "step": 3000,
  "before": {
    "c_free_bytes": 65947340800,
    "cache_free_bytes": 814328520704
  },
  "checkpoint_lr": 5.08036739380023e-06,
  "resume_command": "systemctl --user start splade-long-124m-20261119.service",
  "mean32": 52.37310300905254,
  "after_cleanup": {
    "c_free_bytes": 37974106112,
    "cache_free_bytes": 814332997632
  },
  "resume_log_excerpt": "[INFO] Resumed step 3000/3872; gradient_checkpointing=True\n\n 78%|███████▊  | 3001/3872 [00:09<00:02, 323.41it/s]\n 78%|███████▊  | 3003/3872 [00:22<00:02, 323.41it/s]\n 78%|███████▊  | 3004/3872 [00:27<00:10, 85.70it/s] \n 78%|███████▊  | 3005/3872 [00:33<00:13, 62.96it/s]\n 78%|███████▊  | 3008/3872 [00:52<00:13, 62.96it/s]\n 78%|███████▊  | 3009/3872 [00:58<00:34, 25.29it/s]\n 78%|███████▊  | 3010/3872 [01:04<00:41, 20.78it/s]\n                                                   \n{'loss': 2.8313, 'grad_norm': 81.34319305419922, 'learning_rate': 5.05166475315729e-06, 'base_loss': 0.1557, 'document_regularizer_loss': 0.0204, 'query_regularizer_loss': 0.0009, 'epoch': 1.55, 'document_regularizer_weight': 0.001, 'query_regularizer_weight': 5e-05}\n\n 78%|███████▊  | 3010/3872 [01:04<00:41, 20.78it/s]",
  "finished": "2026-11-22T04:09:47+01:00"
}
```
