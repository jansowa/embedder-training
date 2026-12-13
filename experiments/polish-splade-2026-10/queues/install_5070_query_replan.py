"""Stage/test planner Z1-Z4 now; activate code only after complete U measurements."""
from __future__ import annotations

import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, save_json, now
sys.path.insert(0, str(ROOT))
from queue_5070_query_front import PREFIX, native_baseline_export


def main():
    os.chdir(ROOT)
    if "--status" in sys.argv:
        for unit in ("splade-followup.service", "splade-query-boundary.service", "splade-query-replan.service"):
            subprocess.run(["systemctl", "--user", "status", unit, "--no-pager"])
        for path in (ROOT / "logs/mlm-followup-20261111-state.json", ROOT / f"logs/{PREFIX}-boundary-state.json", ROOT / f"logs/{PREFIX}-activation.json"):
            print(str(path), path.read_text() if path.exists() else "not yet")
        return
    if (ROOT / f"logs/{PREFIX}-activation.json").exists():
        raise ValueError("New plan already active; do not restage code during its arms")
    subprocess.run(["systemctl", "--user", "stop", "splade-query-boundary.service"], check=True)
    import yaml
    folder = Path(__file__).resolve().parent
    queue, staged = folder / "queue_5070_followup.py", folder / "staged/queue_5070_followup.py"
    modules = [folder / name for name in ("queue_5070_query_policy.py", "queue_5070_query_front.py", "queue_5070_replan.py", "activate_5070_query_plan.py")]
    for path in [staged, *modules]:
        ast.parse(path.read_text(), filename=str(path))
    subprocess.run([str(PYTHON), "-m", "pytest", "-q", "tests/test_query_replan.py", "tests/test_followup_queue.py", "tests/test_stage2_queue.py", "tests/test_splade_saved_buffers.py", "tests/test_5070_resume_paths.py"], check=True)
    # Prepare the exact q0 configuration for review without mutating the active
    # follow-up manifest or the running U process.
    original = yaml.safe_load((EXP / "configs/next/5070/mlm-stage2-20261111-t1-a.yaml").read_text())
    q0 = deepcopy(original)
    q0["sentence_transformers"]["query_regularizer_weight"] = 0.0
    q0["runs_dir"] = f"runs/arm-{PREFIX}-t1-a-q0"
    q0_path = EXP / "configs/next/5070" / f"{PREFIX}-t1-a-q0.yaml"
    if q0_path.exists() and yaml.safe_load(q0_path.read_text()) != q0:
        raise ValueError("Prepared q0 YAML differs")
    if not q0_path.exists():
        q0_path.write_text(yaml.safe_dump(q0, sort_keys=False, allow_unicode=True))
    subprocess.run([str(PYTHON), "-m", "training.train", "--config", str(q0_path), "--dry-run"], check=True)
    baseline = native_baseline_export()  # CPU only; never allocates the shared GPU.
    pending_path = ROOT / f"logs/{PREFIX}-pending.json"
    previous = json.loads(pending_path.read_text()) if pending_path.exists() else None
    pending = {"prepared_at": now(), "queue": str(queue), "staged": str(staged),
               "original_queue_sha256": previous["original_queue_sha256"] if previous else digest(queue),
               "staged_sha256": digest(staged), "validated_files": {str(p): digest(p) for p in modules},
               "q0_config": str(q0_path), "q0_config_sha256": digest(q0_path), "native_baseline": str(baseline),
               "plan": str(EXP / "docs/PLAN-5070-QUERY-FRONT-2026-11-12.md"),
               "asymmetric_supported": False, "fallback": "symmetric; both index and queries change with bias",
               "activation_rule": "Only after U training completes 2500 steps AND tiny10/heldout8/cost are saved"}
    save_json(pending_path, pending)
    units = {"splade-query-boundary.service": "activate_5070_query_plan.py", "splade-query-replan.service": "queue_5070_replan.py"}
    unit_root = Path.home() / ".config/systemd/user"
    for unit, script in units.items():
        service = f"""[Unit]
Description=SPLADE planner 12 Nov {'safe U boundary' if 'boundary' in unit else 'query frontier q0 and S1'}
StartLimitIntervalSec=1800
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory={ROOT}
ExecStart={PYTHON} {folder / script}
Environment=PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
Environment=WANDB_MODE=disabled
Environment=ORPHAN_GUARD_EXEMPT=1
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONPATH={ROOT}
Environment=OMP_NUM_THREADS=2
Environment=MKL_NUM_THREADS=2
Restart=on-failure
RestartSec=30
KillMode=control-group
TimeoutStopSec=90
StandardOutput=append:{ROOT}/logs/{unit.removesuffix('.service')}.log
StandardError=inherit

[Install]
WantedBy=default.target
"""
        (unit_root / unit).write_text(service)
        (EXP / "services" / (unit + ".in")).write_text(service.replace(str(ROOT), "@REPO@"))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "splade-query-boundary.service"], check=True)
    # Reload the watcher, not the active U supervisor, when staged metadata is updated.
    subprocess.run(["systemctl", "--user", "restart", "splade-query-boundary.service"], check=True)
    subprocess.run(["systemctl", "--user", "status", "splade-query-boundary.service", "--no-pager"], check=True)
    legacy_state = json.loads((ROOT / "logs/mlm-followup-20261111-state.json").read_text())
    if legacy_state.get("status") == "failed" and "No specified bias variant" in legacy_state.get("error", ""):
        recovery_unit = "splade-u-density-recovery.service"
        recovery_service = service.replace(str(folder / script), str(folder / "recover_5070_u_density.py"))
        recovery_service = recovery_service.replace(f"logs/{unit.removesuffix('.service')}.log", "logs/splade-u-density-recovery.log")
        recovery_service = recovery_service.replace("query frontier q0 and S1", "completed U density calibration recovery")
        (unit_root / recovery_unit).write_text(recovery_service)
        (EXP / "services" / (recovery_unit + ".in")).write_text(recovery_service.replace(str(ROOT), "@REPO@"))
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", recovery_unit], check=True)
    print(json.dumps(pending, indent=2))


if __name__ == "__main__":
    main()
