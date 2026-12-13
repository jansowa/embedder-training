"""Recover only the diagnosed pre-training T1-B buffer-verification failure."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, save_json, now
sys.path.insert(0, str(ROOT))


def main():
    os.chdir(ROOT)
    subprocess.run([str(PYTHON), "-m", "pytest", "-q", "tests/test_splade_saved_buffers.py", "tests/test_splade_checkpoint_compat.py", "tests/test_stage2_queue.py"], check=True)
    manifest = json.loads((ROOT / "logs/mlm-stage2-20261111-manifest.json").read_text())
    spec = manifest["specs"]["t1-b"]
    if digest(Path(spec["start"]) / "model.safetensors") != spec["start_sha256"] or digest(Path(spec["config"])) != spec["config_sha256"]:
        raise ValueError("Frozen T1-B inputs changed")
    active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "splade-stage2.service"]).returncode == 0
    if active:
        raise ValueError("Refusing to interrupt an active T1 service")
    # Verify the actual historical Hub checkpoint on CPU before starting a new worker.
    from sentence_transformers import SparseEncoder
    from training.backends.splade_checkpoint_compat import restore_and_verify_mlm_weights
    model = SparseEncoder(spec["start"], device="cpu", model_kwargs={"device_map": "cpu"})
    verification = restore_and_verify_mlm_weights(model, Path(spec["start"]))
    del model
    cache = (ROOT / "cache/mlm-stage2-20261111").resolve()
    target = (cache / "t1-b").resolve()
    if not target.is_relative_to(cache) or target == cache:
        raise ValueError("Invalid recovery target")
    configs = list(target.glob("**/resolved_config.yaml"))
    if len(configs) != 1:
        raise ValueError("Expected exactly one failed initialization")
    run = configs[0].parent.resolve()
    if not run.is_relative_to(target):
        raise ValueError("Failed run escaped intended output directory")
    prohibited = ("checkpoint-*", "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "model.safetensors", "p1-ab-telemetry.jsonl")
    if any(list(run.rglob(pattern)) for pattern in prohibited):
        raise ValueError("Training artifacts exist; this is not a safe initialization-only retry")
    log = (ROOT / "logs/mlm-stage2-20261111-t1-b-train.log").read_text()
    if "roberta.embeddings.position_ids" not in log or "[TEACHER PILOT]" in log:
        raise ValueError("Unexpected failure; explicit diagnosis required")
    destination = cache / "failed-initialization-t1-b" / str(time.time_ns()) / run.name
    if not destination.resolve().is_relative_to(cache) or destination.exists():
        raise ValueError("Invalid archive destination")
    destination.parent.mkdir(parents=True)
    shutil.move(str(run), str(destination))
    audit = {"time": now(), "reason": "Serialized nonpersistent position_ids buffer is now verified against named_buffers; no trained tensor skipped",
             "failed_run": str(run), "archived_to": str(destination), "verification": verification,
             "config_sha256": spec["config_sha256"], "start_sha256": spec["start_sha256"],
             "compatibility_code_sha256": digest(ROOT / "training/backends/splade_checkpoint_compat.py"),
             "no_optimizer_updates_before_failure": True, "no_files_deleted": True}
    save_json(ROOT / "logs/mlm-stage2-20261111-t1-b-initialization-recovery.json", audit)
    subprocess.run(["systemctl", "--user", "reset-failed", "splade-stage2.service"], check=True)
    subprocess.run(["systemctl", "--user", "start", "splade-stage2.service"], check=True)
    subprocess.run(["systemctl", "--user", "status", "splade-stage2.service", "--no-pager"], check=True)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
