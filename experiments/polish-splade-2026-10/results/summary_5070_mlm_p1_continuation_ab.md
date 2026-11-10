# P1: A/B kontynuacji KL kontra KL+MNRL

Wspólny start: najlepszy tiny10 spośród trzech epok KL; świeży optymalizator w każdym ramieniu.
40 000 tych samych zapytań relevance>=2, jeden pozytyw i 10 negatywów; seed 42, batch 8×4, LR 5e-6, jedna epoka.
Wspólne stałe wagi regularyzacji z wybranego checkpointu; bez ponownej kalibracji biasu. Bez ramienia z wagą 3.

| Wariant | tiny10 | heldout8 | wym./dok | wym./zapytanie | postings/zapytanie |
|---|---:|---:|---:|---:|---:|
| start KL | 60.5097 | 41.27358518240606 | 464.48 | 94.93 | 5969.69 |
| kl | 60.8672 | 41.39917362572008 | 431.78 | 94.88 | 6132.22 |
| kl-mnrl | 60.6345 | — | 471.93 | 102.84 | 7117.79 |

Heldout8 nie uczestniczy w wyborze checkpointu ani ramienia. Wyższy tiny10 wyznacza wariant do oceny heldout8, z uwzględnieniem niezmienionego startu jako kandydata.

```json
{
  "status": "completed",
  "started_at": "2026-11-10T09:18:54+01:00",
  "start": {
    "checkpoint": "/mnt/c/work/embedder-training-v2/cache/mlm-p1-loadable-exports/epoch-3",
    "label": "mlm-p1-ep3",
    "tiny10": 60.50974651972242,
    "density": {
      "doc_active_mean": 464.4807407407407,
      "doc_active_median": 455.0,
      "query_active_mean": 94.93407407407408,
      "query_active_median": 13.0,
      "postings_per_query": 5969.69037037037,
      "flops": 4.421006679534912,
      "doc_weight_sum_mean": 451.9096374511719,
      "query_weight_sum_mean": 95.71760559082031,
      "min_weight": {
        "0.05": {
          "doc_active_mean": 453.42,
          "doc_active_median": 444.5,
          "query_active_mean": 92.76074074074074,
          "query_active_median": 13.0,
          "postings_per_query": 5713.838518518519,
          "flops": 4.4159255027771,
          "doc_weight_sum_mean": 451.602783203125,
          "query_weight_sum_mean": 95.65653228759766
        }
      }
    },
    "measured_at": "2026-11-10T07:33:00+01:00",
    "evaluation_seconds": 593.14,
    "source_checkpoint": "runs/arm-mlm-p1/sentence-transformers/splade/sdadas_polish-distilroberta-lr-2e-05-ep-3-loss-sparse_distill_kl_div-docreg-0_003-20261107-160555/epoch-checkpoints/epoch-0003-step-32595",
    "epoch": 3,
    "heldout8": 41.27358518240606
  },
  "start_provenance": {
    "checkpoint": "/mnt/c/work/embedder-training-v2/cache/mlm-p1-loadable-exports/epoch-3",
    "source_checkpoint": "runs/arm-mlm-p1/sentence-transformers/splade/sdadas_polish-distilroberta-lr-2e-05-ep-3-loss-sparse_distill_kl_div-docreg-0_003-20261107-160555/epoch-checkpoints/epoch-0003-step-32595",
    "epoch": 3,
    "weights_sha256": "112cec832cbdf40a2a64c8eecbf54d132a16308c992383b719f105c83ca5de25",
    "regularizers": {
      "document": 0.0019200000000000003,
      "query": 9.600000000000002e-05,
      "source_step": 32500,
      "history": "runs/arm-mlm-p1/sentence-transformers/splade/sdadas_polish-distilroberta-lr-2e-05-ep-3-loss-sparse_distill_kl_div-docreg-0_003-20261107-160555/epoch-checkpoints/epoch-0003-step-32595/regularizer_control.json",
      "history_sha256": "a2bd45b8e0f0c6a7127688fb7cd2860ff4d2f671dc90ab6deefbe88ef039d6a8"
    },
    "selection": "highest tiny10 across all three KL epochs; heldout8 ignored"
  },
  "data_rows": 40000,
  "data_sha256": "9979c907979cb8783c1f7e62954d2d82555b94ca5438ac9a0b7b57ebd29e1f83",
  "smoke": {
    "tag": "smoke",
    "config": "/mnt/c/work/embedder-training-v2/logs/mlm-p1-continue-ab-smoke-bound.yaml",
    "config_sha256": "f292974cdec8c0c8e56389d427bad38d1d4ee1e753c3f53869b902620895c65b",
    "started_at": "2026-11-10T08:02:43+01:00",
    "steps": 20,
    "epoch": 0.016,
    "output_dir": "runs/arm-mlm-p1-continue-ab-smoke/sentence-transformers/splade/mnt_c_work_embedder-training-v2_cache_mlm-p1-loadable-exports_epoch-3-lr-5e-06-ep-1-loss-sparse_kl_plus_mnrl-docreg-0_0019200000000000003-20261110-080243",
    "final": "runs/arm-mlm-p1-continue-ab-smoke/sentence-transformers/splade/mnt_c_work_embedder-training-v2_cache_mlm-p1-loadable-exports_epoch-3-lr-5e-06-ep-1-loss-sparse_kl_plus_mnrl-docreg-0_0019200000000000003-20261110-080243/final",
    "seconds": 102.62238632699882,
    "components_mean": {
      "kl": 0.4766866646707058,
      "mnrl": 0.34690439626574515
    },
    "components_last_log": {
      "kl": 0.4766866646707058,
      "mnrl": 0.34690439626574515
    },
    "finished_at": "2026-11-10T08:04:26+01:00"
  },
  "comparison": {
    "mnrl_minus_kl_tiny10": -0.23267117177997676,
    "kl_minus_start_tiny10": 0.35742922723682113,
    "mnrl_minus_start_tiny10": 0.12475805545684437,
    "mnrl_over_kl_cost_ratios": {
      "doc_active_mean": 1.0929950489104514,
      "query_active_mean": 1.0839520630831088,
      "postings_per_query": 1.1607201162239955
    },
    "next_stage": "Review tiny10 and cost changes before choosing full relevance>=2 validation (301042 rows) or n5+kj fine-tuning (20292 rows plus a selected MS MARCO supplement)."
  },
  "finished_at": "2026-11-10T12:11:16+01:00",
  "selected_label": "mlm-p1-continue-ab-kl",
  "selected_checkpoint": "runs/arm-mlm-p1-continue-ab-kl/sentence-transformers/splade/mnt_c_work_embedder-training-v2_cache_mlm-p1-loadable-exports_epoch-3-lr-5e-06-ep-1-loss-sparse_distill_kl_div-docreg-0_0019200000000000003-20261110-080443/final"
}
```
