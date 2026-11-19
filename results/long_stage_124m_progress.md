# Długi etap 124M — MS MARCO

Aktualizacja: 2026-11-19T10:15:02+01:00

{
  "W": "met",
  "cycles": [],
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
  "gradient_checkpointing": false,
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
