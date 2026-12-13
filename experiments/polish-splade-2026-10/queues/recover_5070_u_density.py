"""Finish measurement of completed U with an extended density grid; never train."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now
sys.path.insert(0, str(ROOT))


def main():
    import fcntl
    os.chdir(ROOT)
    result_path = EXP / "results/data/mlm-followup-20261111.json"
    result = json.loads(result_path.read_text())
    if "u" in result:
        return
    active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "splade-followup.service"]).returncode == 0
    if active:
        raise ValueError("Do not replace an active U training/measurement supervisor")
    trained_path = ROOT / "logs/mlm-followup-20261111-u-training.json"
    trained = json.loads(trained_path.read_text())
    if not trained["completed"] or trained["step"] != 2500 or trained["max_steps"] != 2500:
        raise ValueError("U training is not complete")
    model = ROOT / trained["final"]
    if digest(model / "model.safetensors") != trained["final_sha256"]:
        raise ValueError("Completed U raw weights changed")
    config_path = Path(trained["inputs"]["config"])
    if digest(config_path) != trained["inputs"]["config_sha256"]:
        raise ValueError("Original U configuration changed")
    queue_path = Path(__file__).with_name("staged") / "queue_5070_followup.py"
    pending = json.loads((ROOT / "logs/mlm-query-replan-20261112-pending.json").read_text())
    if digest(queue_path) != pending["staged_sha256"]:
        raise ValueError("Extended measurement code has not been validated")
    spec = importlib.util.spec_from_file_location("u_density_recovery", queue_path)
    followup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(followup)
    followup.bind_measurements()
    env = dict(os.environ, WANDB_MODE="disabled", ORPHAN_GUARD_EXEMPT="1", PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PIRB_DTYPE="fp16", REGIMES_ROOT=str(EXP / "results-regimes"), RESULTS_ROOT=str(EXP / "results"))
    with (ROOT / "logs/gpu_5070.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
            raise ValueError("GPU is occupied; do not overlap jobs")
        control_density = result["p0"]["density"]["mean"]
        measured = followup.measured_arm(model, "u", control_density, env)
        if digest(model / "model.safetensors") != trained["final_sha256"]:
            raise ValueError("Raw U weights changed during measurement")
        result["u"] = measured
        result["status"] = "u_completed_after_extended_density_calibration"
        result.setdefault("deviations", []).append("U density 617.95 raw and 542.38 at T=0.20 exceeded P0=419.7174; extended bias by 0.05 steps without retraining, selecting first matching form")
        save_json(ROOT / "logs/mlm-followup-20261111-u-density-recovery.json", {
            "time": now(), "training_result": str(trained_path), "raw_final_sha256": trained["final_sha256"],
            "training_repeated": False, "selected": measured["selected"], "tiny10": measured["tiny10"], "heldout8": measured["heldout8"]})
        followup.save_report(result)
        # The waiting boundary supervisor now sees complete U and takes over.


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        save_json(ROOT / "logs/mlm-followup-20261111-u-density-recovery-error.json", {"time": now(), "error": str(exc)})
        raise
