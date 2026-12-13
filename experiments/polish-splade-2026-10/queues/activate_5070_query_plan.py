"""Wait for fully measured U, then atomically activate the planner's new boundary."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now

PREFIX = "mlm-query-replan-20261112"
PENDING = ROOT / f"logs/{PREFIX}-pending.json"
ACTIVATION = ROOT / f"logs/{PREFIX}-activation.json"
STATE = ROOT / f"logs/{PREFIX}-boundary-state.json"
LEGACY_STATE = ROOT / "logs/mlm-followup-20261111-state.json"
RESULT = EXP / "results/data/mlm-followup-20261111.json"


def completed_u(result, trained):
    if "u" not in result or not trained.get("completed") or trained.get("step") != 2500 or trained.get("max_steps") != 2500:
        return False
    arm = result["u"]
    return all(isinstance(arm.get(name, {}).get("score"), (int, float)) and math.isfinite(arm[name]["score"])
               for name in ("tiny10", "heldout8")) and "cost" in arm and "selected" in arm


def main():
    pending = json.loads(PENDING.read_text())
    queue = Path(pending["queue"])
    staged = Path(pending["staged"])
    if digest(staged) != pending["staged_sha256"]:
        raise ValueError("Staged queue changed after validation")
    if ACTIVATION.exists():
        if digest(queue) != pending["staged_sha256"]:
            raise ValueError("Activated source differs from validated queue")
        subprocess.run(["systemctl", "--user", "disable", "splade-followup.service"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", "splade-query-replan.service"], check=True)
        return
    while True:
        result = json.loads(RESULT.read_text()) if RESULT.exists() else {}
        training_path = ROOT / "logs/mlm-followup-20261111-u-training.json"
        trained = json.loads(training_path.read_text()) if training_path.exists() else {}
        if completed_u(result, trained):
            for taskset, count in (("tiny10", 10), ("heldout8", 8)):
                scored = json.loads(Path(result["u"][taskset]["file"]).read_text())
                if scored.get("n_tasks") != count or len(scored.get("tasks", {})) != count:
                    raise ValueError("U evaluation is incomplete; cannot activate boundary")
            break
        save_json(STATE, {"status": "waiting_full_u_measurement", "updated_at": now(),
                          "reason": "Do not interrupt active U training or its measurements"})
        # Metadata-only polling; no model import or GPU allocation.
        previous = RESULT.stat().st_mtime_ns if RESULT.exists() else None
        last_heartbeat = time.monotonic()
        while (RESULT.stat().st_mtime_ns if RESULT.exists() else None) == previous:
            time.sleep(0.1)
            if time.monotonic() - last_heartbeat >= 30:
                save_json(STATE, {"status": "waiting_full_u_measurement", "updated_at": now(), "active_U_untouched": True})
                last_heartbeat = time.monotonic()
    for name, expected in pending["validated_files"].items():
        if digest(Path(name)) != expected:
            raise ValueError("A validated replanning module changed")
    if digest(queue) not in {pending["original_queue_sha256"], pending["staged_sha256"]}:
        raise ValueError("Active queue source changed unexpectedly")
    # U has completed both training and all requested measurements. The old
    # supervisor must now release GPU before it starts the next mining stage.
    subprocess.run(["systemctl", "--user", "disable", "--now", "splade-followup.service"], check=True)
    if digest(Path(trained["final"]) / "model.safetensors") != trained["final_sha256"]:
        raise ValueError("Completed U final changed")
    backup = ROOT / f"logs/{PREFIX}-old-followup.py"
    if not backup.exists():
        shutil.copy2(queue, backup)
    temporary = queue.with_name(queue.name + ".replan.tmp")
    temporary.write_bytes(staged.read_bytes())
    temporary.replace(queue)
    record = {"status": "activated_after_completed_u", "activated_at": now(), "u_training": str(training_path),
              "u_tiny10": result["u"]["tiny10"], "u_heldout8": result["u"]["heldout8"],
              "old_queue_disabled": True, "original_queue_sha256": pending["original_queue_sha256"],
              "new_queue_sha256": digest(queue), "old_source_backup": str(backup),
              "plan": str(EXP / "docs/PLAN-5070-QUERY-FRONT-2026-11-12.md"),
              "next": "Z2 frontier -> Z3 q0 -> mined pilot -> S1 -> matching stage2"}
    save_json(ACTIVATION, record)
    save_json(STATE, record)
    save_json(LEGACY_STATE, {"status": "replan_boundary_reached", "updated_at": now(), "activation": str(ACTIVATION)})
    subprocess.run(["systemctl", "--user", "enable", "--now", "splade-query-replan.service"], check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        save_json(STATE, {"status": "failed", "updated_at": now(), "error": str(exc)})
        raise
