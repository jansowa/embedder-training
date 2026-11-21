# Długi etap 124M — MS MARCO

Aktualizacja: 2026-11-21T07:56:57+01:00

{
  "W": "met",
  "cycles": [
    {
      "cycle": 2,
      "start": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-1/train/sentence-transformers/splade/mnt_d_work_splade-124m_pkg-5070-124m-20261119_models_arm-b1-rc-s1p4-lr-2e-5-ep-1-loss-sparse_distill_kl_div-docreg-0_001/final",
      "training": {
        "start": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-1/train/sentence-transformers/splade/mnt_d_work_splade-124m_pkg-5070-124m-20261119_models_arm-b1-rc-s1p4-lr-2e-5-ep-1-loss-sparse_distill_kl_div-docreg-0_001/final",
        "start_sha256": "ef23c09ce9872745ed9057d92fb2e68ae8c6fba9c8532a04bd2aeb92d96f32a5",
        "config": "/mnt/c/work/embedder-training-v2/experiments/polish-splade-2026-10/configs/long-msmarco-124m-20261119/cycle-2.yaml",
        "config_sha256": "c2f3300537804d626f722be110c00363b9ce0be5c1645265f4bef272c89a696f",
        "data_sha256": "4d87b48d972de34151c0a3f17fe86d6acc18e96c653984e1e61660b6ce438be8",
        "completed": true,
        "steps": [
          {
            "step": 2001,
            "gpu_step_ms": 7682.0107421875,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2559283200,
            "reserved_bytes": 2753560576
          },
          {
            "step": 2002,
            "gpu_step_ms": 6327.50439453125,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2559283200,
            "reserved_bytes": 2908749824
          },
          {
            "step": 2003,
            "gpu_step_ms": 6144.65625,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2588316672,
            "reserved_bytes": 2908749824
          },
          {
            "step": 2004,
            "gpu_step_ms": 6013.1611328125,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2588316672,
            "reserved_bytes": 2921332736
          },
          {
            "step": 2005,
            "gpu_step_ms": 6195.06591796875,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2606310400,
            "reserved_bytes": 2921332736
          },
          {
            "step": 2006,
            "gpu_step_ms": 6213.943359375,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2606310400,
            "reserved_bytes": 2921332736
          },
          {
            "step": 2007,
            "gpu_step_ms": 6398.42626953125,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606310400,
            "reserved_bytes": 2921332736
          },
          {
            "step": 2008,
            "gpu_step_ms": 5954.30810546875,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606310400,
            "reserved_bytes": 2921332736
          },
          {
            "step": 2009,
            "gpu_step_ms": 5905.03466796875,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606310400,
            "reserved_bytes": 2921332736
          },
          {
            "step": 2010,
            "gpu_step_ms": 6058.69873046875,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606310400,
            "reserved_bytes": 2923429888
          },
          {
            "step": 2011,
            "gpu_step_ms": 6011.04931640625,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606310400,
            "reserved_bytes": 2923429888
          },
          {
            "step": 2012,
            "gpu_step_ms": 5846.62353515625,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2631851520,
            "reserved_bytes": 2923429888
          },
          {
            "step": 2013,
            "gpu_step_ms": 5869.15673828125,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2631851520,
            "reserved_bytes": 2923429888
          },
          {
            "step": 2014,
            "gpu_step_ms": 5892.16259765625,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2656862208,
            "reserved_bytes": 2923429888
          },
          {
            "step": 2015,
            "gpu_step_ms": 6082.80224609375,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2656862208,
            "reserved_bytes": 2923429888
          },
          {
            "step": 2016,
            "gpu_step_ms": 6802.70556640625,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2656862208,
            "reserved_bytes": 2923429888
          }
        ],
        "started": "2026-11-20T15:12:55+01:00",
        "execution_overrides": {
          "gradient_checkpointing": true
        },
        "resume_from_checkpoint": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-2/train/checkpoint-2000",
        "resume_step": 2000,
        "weight_restore": {
          "verified_tensors": 203,
          "decoder_bias_restored": true
        },
        "loaded_bias_mean": -1.2753586769104004,
        "resume_weight_restore": {
          "verified_tensors": 203,
          "decoder_bias_restored": true
        },
        "output_dir": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-2/train",
        "step": 9721,
        "max_steps": 9721,
        "final": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-2/train/final",
        "final_sha256": "e26a746ac9446b86e0a4d29ca29fecd871db84afece3a2b9e91bebc74aa53f41",
        "finished": "2026-11-21T04:08:09+01:00"
      },
      "control": {
        "rows": 311080,
        "teacher_positive_mass_median": 0.962396043446425,
        "negative_above_positive_fraction": 0.057493249324932494,
        "miner_positive_first_fraction": 0.9128359264497878,
        "new_negatives_fraction": 0.5737482319660537,
        "cycle1_3060_comparison": null
      },
      "measurement": {
        "model": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-2/measure/bias-0.25",
        "bias": 0.25,
        "cost": {
          "doc_active_mean": 371.6066666666667,
          "query_active_mean": 123.25703703703704,
          "query_active_median": 72.0,
          "postings_per_query": 13464.182962962963,
          "postings_per_query_median": 9288.0,
          "postings_per_query_p95": 38707.34999999999,
          "query_weight_sum_mean": 54.00375747680664,
          "per_task": {
            "maupqa-gpt3-cc": {
              "n": 150,
              "query_active_mean": 69.24666666666667,
              "postings_per_query": 8903.48
            },
            "maupqa-mkqa": {
              "n": 150,
              "query_active_mean": 62.06,
              "postings_per_query": 7190.693333333334
            },
            "maupqa-poleval2021-pairs": {
              "n": 150,
              "query_active_mean": 65.62,
              "postings_per_query": 7518.333333333333
            },
            "maupqa-templates": {
              "n": 150,
              "query_active_mean": 64.0,
              "postings_per_query": 7282.04
            },
            "arguana-pl": {
              "n": 150,
              "query_active_mean": 431.76,
              "postings_per_query": 38130.42
            },
            "nfcorpus-pl": {
              "n": 150,
              "query_active_mean": 57.92,
              "postings_per_query": 7785.18
            },
            "scifact-pl": {
              "n": 150,
              "query_active_mean": 201.26,
              "postings_per_query": 23401.046666666665
            },
            "gpt-exams": {
              "n": 150,
              "query_active_mean": 71.08,
              "postings_per_query": 9879.546666666667
            },
            "poleval-2022-test-A-allegro-faq": {
              "n": 75,
              "query_active_mean": 87.86666666666666,
              "postings_per_query": 11257.946666666667
            },
            "poleval-2022-test-B-allegro-faq": {
              "n": 75,
              "query_active_mean": 84.86666666666666,
              "postings_per_query": 10915.866666666667
            }
          },
          "without_arguana": {
            "n": 1200,
            "query_active_mean": 84.69416666666666,
            "postings_per_query": 10380.903333333334
          }
        },
        "tiny10": {
          "score": 64.92129100163017,
          "tasks": {
            "maupqa-gpt3-cc": 18.850913519541056,
            "maupqa-mkqa": 67.3072049693904,
            "maupqa-poleval2021-pairs": 83.98735695631615,
            "maupqa-templates": 76.89299876800936,
            "poleval-2022-test-A-allegro-faq": 79.06374692800578,
            "poleval-2022-test-B-allegro-faq": 75.1196626728159,
            "arguana-pl": 48.191415028612695,
            "nfcorpus-pl": 33.758835492490945,
            "scifact-pl": 66.95378312995567,
            "gpt-exams": 99.08699255116369
          },
          "file": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-2/measure/tiny10/results.json"
        }
      },
      "gain_tiny10_vs_s1p4": 0.30129100163016176
    },
    {
      "cycle": 1,
      "start": "/mnt/d/work/splade-124m/pkg-5070-124m-20261119/models/arm-b1-rc-s1p4",
      "training": {
        "start": "/mnt/d/work/splade-124m/pkg-5070-124m-20261119/models/arm-b1-rc-s1p4",
        "start_sha256": "7b9c96fce598e35aa28490d6245ede648a1afa1a1487033941c5d4cd30110f40",
        "config": "/mnt/c/work/embedder-training-v2/experiments/polish-splade-2026-10/configs/long-msmarco-124m-20261119/cycle-1.yaml",
        "config_sha256": "453bd07b457fd0d919cfce008763f8bac44bcd7d6f7972833c882079722282f9",
        "data_sha256": "249498adbbfac7e346e1402c9bb39fdc8cca39a43ae3166d99c0bc58dc7c13af",
        "completed": true,
        "steps": [
          {
            "step": 3001,
            "gpu_step_ms": 7296.513671875,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2589520896,
            "reserved_bytes": 2782920704
          },
          {
            "step": 3002,
            "gpu_step_ms": 5868.9921875,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2589520896,
            "reserved_bytes": 2789212160
          },
          {
            "step": 3003,
            "gpu_step_ms": 5951.93603515625,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2589520896,
            "reserved_bytes": 2789212160
          },
          {
            "step": 3004,
            "gpu_step_ms": 5914.552734375,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2590378496,
            "reserved_bytes": 2808086528
          },
          {
            "step": 3005,
            "gpu_step_ms": 5871.03369140625,
            "optimizer_step_skipped": true,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3006,
            "gpu_step_ms": 5971.369140625,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3007,
            "gpu_step_ms": 5929.255859375,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3008,
            "gpu_step_ms": 5851.3251953125,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3009,
            "gpu_step_ms": 5836.541015625,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3010,
            "gpu_step_ms": 5992.00537109375,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3011,
            "gpu_step_ms": 5978.65576171875,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3012,
            "gpu_step_ms": 5898.98583984375,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3013,
            "gpu_step_ms": 5915.3623046875,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3014,
            "gpu_step_ms": 6086.853515625,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3015,
            "gpu_step_ms": 5849.11474609375,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          },
          {
            "step": 3016,
            "gpu_step_ms": 6699.08935546875,
            "optimizer_step_skipped": false,
            "allocated_bytes": 2606645760,
            "reserved_bytes": 2963275776
          }
        ],
        "started": "2026-11-19T21:52:12+01:00",
        "execution_overrides": {
          "gradient_checkpointing": true
        },
        "resume_from_checkpoint": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-1/train/sentence-transformers/splade/mnt_d_work_splade-124m_pkg-5070-124m-20261119_models_arm-b1-rc-s1p4-lr-2e-5-ep-1-loss-sparse_distill_kl_div-docreg-0_001/checkpoint-3000",
        "resume_step": 3000,
        "weight_restore": {
          "verified_tensors": 203,
          "decoder_bias_restored": true
        },
        "loaded_bias_mean": -1.274559497833252,
        "resume_weight_restore": {
          "verified_tensors": 203,
          "decoder_bias_restored": true
        },
        "output_dir": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-1/train/sentence-transformers/splade/mnt_d_work_splade-124m_pkg-5070-124m-20261119_models_arm-b1-rc-s1p4-lr-2e-5-ep-1-loss-sparse_distill_kl_div-docreg-0_001",
        "step": 9721,
        "max_steps": 9721,
        "final": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-1/train/sentence-transformers/splade/mnt_d_work_splade-124m_pkg-5070-124m-20261119_models_arm-b1-rc-s1p4-lr-2e-5-ep-1-loss-sparse_distill_kl_div-docreg-0_001/final",
        "final_sha256": "ef23c09ce9872745ed9057d92fb2e68ae8c6fba9c8532a04bd2aeb92d96f32a5",
        "finished": "2026-11-20T08:54:09+01:00"
      },
      "control": {
        "rows": 311080,
        "teacher_positive_mass_median": 0.9641397826918954,
        "negative_above_positive_fraction": 0.05613668509708113,
        "miner_positive_first_fraction": 0.891950623633792,
        "new_negatives_fraction": null,
        "cycle1_3060_comparison": "omitted with user approval; original negative lists absent"
      },
      "measurement": {
        "model": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-1/measure/bias-0.25",
        "bias": 0.25,
        "cost": {
          "doc_active_mean": 384.4340740740741,
          "query_active_mean": 125.55407407407408,
          "query_active_median": 71.0,
          "postings_per_query": 15052.782222222222,
          "postings_per_query_median": 9979.0,
          "postings_per_query_p95": 44419.04999999999,
          "query_weight_sum_mean": 54.16240692138672,
          "per_task": {
            "maupqa-gpt3-cc": {
              "n": 150,
              "query_active_mean": 68.21333333333334,
              "postings_per_query": 9521.713333333333
            },
            "maupqa-mkqa": {
              "n": 150,
              "query_active_mean": 61.79333333333334,
              "postings_per_query": 7795.166666666667
            },
            "maupqa-poleval2021-pairs": {
              "n": 150,
              "query_active_mean": 64.59333333333333,
              "postings_per_query": 7953.386666666666
            },
            "maupqa-templates": {
              "n": 150,
              "query_active_mean": 63.35333333333333,
              "postings_per_query": 7708.0
            },
            "arguana-pl": {
              "n": 150,
              "query_active_mean": 443.84,
              "postings_per_query": 44545.306666666664
            },
            "nfcorpus-pl": {
              "n": 150,
              "query_active_mean": 58.22666666666667,
              "postings_per_query": 8305.42
            },
            "scifact-pl": {
              "n": 150,
              "query_active_mean": 214.05333333333334,
              "postings_per_query": 26689.96
            },
            "gpt-exams": {
              "n": 150,
              "query_active_mean": 69.72,
              "postings_per_query": 10555.26
            },
            "poleval-2022-test-A-allegro-faq": {
              "n": 75,
              "query_active_mean": 87.92,
              "postings_per_query": 12652.093333333334
            },
            "poleval-2022-test-B-allegro-faq": {
              "n": 75,
              "query_active_mean": 84.46666666666667,
              "postings_per_query": 12149.56
            }
          },
          "without_arguana": {
            "n": 1200,
            "query_active_mean": 85.76833333333333,
            "postings_per_query": 11366.216666666667
          }
        },
        "tiny10": {
          "score": 64.929421268772,
          "tasks": {
            "maupqa-gpt3-cc": 18.837277946982287,
            "maupqa-mkqa": 67.20451087098861,
            "maupqa-poleval2021-pairs": 83.81768839293942,
            "maupqa-templates": 76.77249005940851,
            "poleval-2022-test-A-allegro-faq": 79.40778880693452,
            "poleval-2022-test-B-allegro-faq": 75.50984812480068,
            "arguana-pl": 47.6896684124718,
            "nfcorpus-pl": 33.709308789739104,
            "scifact-pl": 67.23574775903953,
            "gpt-exams": 99.1098835244155
          },
          "file": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/cycle-1/measure/tiny10/results.json"
        }
      },
      "gain_tiny10_vs_s1p4": 0.3094212687719988
    }
  ],
  "omitted_only": "cycle-1 negative overlap versus 3060",
  "started": "2026-11-19T10:12:30+01:00",
  "smoke_control": {
    "rows": 300,
    "teacher_positive_mass_median": 0.9986341477234213,
    "negative_above_positive_fraction": 0.0,
    "miner_positive_first_fraction": 0.98,
    "new_negatives_fraction": null,
    "cycle1_3060_comparison": "omitted with user approval; original negative lists absent"
  },
  "gradient_checkpointing": true,
  "profile": {
    "start": "/mnt/d/work/splade-124m/pkg-5070-124m-20261119/models/arm-b1-rc-s1p4",
    "start_sha256": "7b9c96fce598e35aa28490d6245ede648a1afa1a1487033941c5d4cd30110f40",
    "config": "/mnt/c/work/embedder-training-v2/experiments/polish-splade-2026-10/configs/long-msmarco-124m-20261119/profile-no-gc.yaml",
    "config_sha256": "707ca9621a4a1216a681f90a0e311c32c91548db9531ad2b2dd2a125e3eb6fd0",
    "data_sha256": "3c54e8519ac0c67a0e5398b475ec97a3a1640582966362e65e56317dee6c9157",
    "completed": true,
    "steps": [
      {
        "step": 1,
        "gpu_step_ms": 5699.75390625,
        "optimizer_step_skipped": true,
        "allocated_bytes": 4681286656,
        "reserved_bytes": 4945084416
      },
      {
        "step": 2,
        "gpu_step_ms": 4117.75732421875,
        "optimizer_step_skipped": true,
        "allocated_bytes": 4681286656,
        "reserved_bytes": 4945084416
      },
      {
        "step": 3,
        "gpu_step_ms": 4139.44189453125,
        "optimizer_step_skipped": true,
        "allocated_bytes": 4681286656,
        "reserved_bytes": 4945084416
      },
      {
        "step": 4,
        "gpu_step_ms": 4135.4091796875,
        "optimizer_step_skipped": true,
        "allocated_bytes": 4691854336,
        "reserved_bytes": 4945084416
      },
      {
        "step": 5,
        "gpu_step_ms": 4246.72998046875,
        "optimizer_step_skipped": false,
        "allocated_bytes": 4714228224,
        "reserved_bytes": 4945084416
      },
      {
        "step": 6,
        "gpu_step_ms": 4075.00634765625,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5678221824,
        "reserved_bytes": 5926551552
      },
      {
        "step": 7,
        "gpu_step_ms": 4045.5478515625,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5678221824,
        "reserved_bytes": 5926551552
      },
      {
        "step": 8,
        "gpu_step_ms": 4070.5263671875,
        "optimizer_step_skipped": true,
        "allocated_bytes": 5678221824,
        "reserved_bytes": 5937037312
      },
      {
        "step": 9,
        "gpu_step_ms": 4179.0517578125,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5745013760,
        "reserved_bytes": 5937037312
      },
      {
        "step": 10,
        "gpu_step_ms": 1648.108154296875,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5745013760,
        "reserved_bytes": 5937037312
      },
      {
        "step": 11,
        "gpu_step_ms": 3841.6552734375,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5745013760,
        "reserved_bytes": 5937037312
      },
      {
        "step": 12,
        "gpu_step_ms": 3871.280029296875,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5745013760,
        "reserved_bytes": 5937037312
      },
      {
        "step": 13,
        "gpu_step_ms": 3876.16796875,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5745013760,
        "reserved_bytes": 5937037312
      },
      {
        "step": 14,
        "gpu_step_ms": 4026.50634765625,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5805004800,
        "reserved_bytes": 5937037312
      },
      {
        "step": 15,
        "gpu_step_ms": 3947.251220703125,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5805004800,
        "reserved_bytes": 5937037312
      },
      {
        "step": 16,
        "gpu_step_ms": 3896.537353515625,
        "optimizer_step_skipped": false,
        "allocated_bytes": 5805004800,
        "reserved_bytes": 5937037312
      }
    ],
    "started": "2026-11-19T10:13:41+01:00",
    "weight_restore": {
      "verified_tensors": 203,
      "decoder_bias_restored": true
    },
    "loaded_bias_mean": -1.274559497833252,
    "output_dir": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/profile-no-gc/train/sentence-transformers/splade/mnt_d_work_splade-124m_pkg-5070-124m-20261119_models_arm-b1-rc-s1p4-lr-2e-5-ep-1-loss-sparse_distill_kl_div-docreg-0_001",
    "step": 16,
    "max_steps": 16,
    "final": "/mnt/c/work/embedder-training-v2/cache/long-msmarco-124m-20261119/profile-no-gc/train/sentence-transformers/splade/mnt_d_work_splade-124m_pkg-5070-124m-20261119_models_arm-b1-rc-s1p4-lr-2e-5-ep-1-loss-sparse_distill_kl_div-docreg-0_001/final",
    "final_sha256": "5435760e481b37d4acfc199ed240168abfd007b6c6b30bcf2e8df85478d851f4",
    "finished": "2026-11-19T10:14:58+01:00"
  },
  "estimate": {
    "gpu_optimizer_step_seconds": 3.947251220703125,
    "rows_per_optimizer_step": 32,
    "train_hours_per_311080_rows": 10.659771213243273,
    "teacher_mining_hours_not_yet_measured": true
  }
}
