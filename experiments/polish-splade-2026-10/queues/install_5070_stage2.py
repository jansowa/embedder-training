"""Install the authorized T1 service and an isolated working copy of transferred kitchen tools."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, save_json
from prepare_5070_stage2 import PREFIX, TRANSFER


def main():
    os.chdir(ROOT)
    from prepare_5070_stage2 import MANIFEST
    from queue_5070_p1_train import digest
    import yaml
    manifest = json.loads(MANIFEST.read_text())
    if any(yaml.safe_load(Path(spec["config"]).read_text())["sentence_transformers"].get("splade_fused_head") != "exact" for spec in manifest["specs"].values()):
        state_path = ROOT / f"logs/{PREFIX}-state.json"
        if state_path.exists() and json.loads(state_path.read_text())["status"] != "waiting_active_p1":
            raise ValueError("Cannot refresh a T1 recipe after GPU work has started")
        subprocess.run(["systemctl", "--user", "stop", "splade-stage2.service"], check=True)
        shutil.copy2(MANIFEST, MANIFEST.with_suffix(".before-fused-correction.json"))
        for spec in manifest["specs"].values():
            config_path = Path(spec["config"])
            config = yaml.safe_load(config_path.read_text())
            config["sentence_transformers"]["splade_fused_head"] = "exact"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
            spec["config_sha256"] = digest(config_path)
        manifest["deviations"][0] = "Preserved supported splade_fused_head: exact; corrected before any T1 GPU work; no training/ changes"
        save_json(MANIFEST, manifest)
    # This CPU check must succeed before a durable GPU queue is installed.
    subprocess.run([str(PYTHON), "-m", "pytest", "-q", "tests/test_stage2_queue.py", "tests/test_teacher_pilots_queue.py"], check=True)
    subprocess.run([str(PYTHON), str(Path(__file__).with_name("report_5070_stage2_reference.py"))], check=True)
    kitchen = Path("/mnt/c/work/data-kitchen/retrieval-data-kitchen-stage2-20261111")
    kitchen.mkdir(exist_ok=True)
    from queue_5070_p1_train import digest
    for source in (TRANSFER / "kitchen").rglob("*.py"):
        target = kitchen / source.relative_to(TRANSFER / "kitchen")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target) != digest(source):
            raise ValueError(f"Refusing to overwrite working kitchen tool: {target}")
        if not target.exists():
            shutil.copy2(source, target)
    subprocess.run([str(PYTHON), "-m", "pytest", "-q", str(kitchen / "tests/test_splade_mine_row_negatives.py")], cwd=kitchen, check=True)
    service = f"""[Unit]
Description=SPLADE references and matched stage 2 T1-A T1-B (2026-11-11)
StartLimitIntervalSec=1800
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory={ROOT}
ExecStart={PYTHON} {Path(__file__).with_name('queue_5070_stage2.py')}
Environment=PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
Environment=WANDB_MODE=disabled
Environment=ORPHAN_GUARD_EXEMPT=1
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONPATH={ROOT}
Restart=on-failure
RestartSec=20
KillMode=control-group
TimeoutStopSec=90
StandardOutput=append:{ROOT}/logs/{PREFIX}-service.log
StandardError=inherit

[Install]
WantedBy=default.target
"""
    path = Path.home() / ".config/systemd/user/splade-stage2.service"
    path.write_text(service)
    (EXP / "services/splade-stage2.service.in").write_text(service.replace(str(ROOT), "@REPO@"))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "splade-stage2.service"], check=True)
    subprocess.run(["systemctl", "--user", "status", "splade-stage2.service", "--no-pager"], check=True)
    print(json.dumps({"service": str(path), "kitchen_working_copy": str(kitchen)}))


if __name__ == "__main__":
    if "--resume-reference" in sys.argv:
        os.chdir(ROOT)
        state = json.loads((ROOT / f"logs/{PREFIX}-state.json").read_text())
        if state["status"] != "failed" or "Density reference" not in state.get("error", ""):
            raise ValueError("Only the diagnosed reference-density failure can be restarted here")
        subprocess.run([str(PYTHON), "-m", "pytest", "-q", "tests/test_stage2_queue.py"], check=True)
        subprocess.run(["systemctl", "--user", "reset-failed", "splade-stage2.service"], check=True)
        subprocess.run(["systemctl", "--user", "start", "splade-stage2.service"], check=True)
    elif "--status" in sys.argv:
        os.chdir(ROOT)
        for name in ("splade-teacher-pilots.service", "splade-stage2.service"):
            subprocess.run(["systemctl", "--user", "status", name, "--no-pager"])
        for name in ("mlm-teacher-pilots-20261111-state.json", "mlm-teacher-pilots-20261111-p1-soup-v12-checkpoints.json", f"{PREFIX}-state.json"):
            path = ROOT / "logs" / name
            print(name, path.read_text() if path.exists() else "missing")
        print("C free bytes:", shutil.disk_usage("/mnt/c").free)
    elif "--report-only" in sys.argv:
        os.chdir(ROOT)
        subprocess.run([str(PYTHON), str(Path(__file__).with_name("report_5070_stage2_reference.py"))], check=True)
    elif "--preflight" in sys.argv:
        os.chdir(ROOT)
        from prepare_5070_stage2 import MANIFEST
        for spec in json.loads(MANIFEST.read_text())["specs"].values():
            subprocess.run([str(PYTHON), "-m", "training.train", "--config", spec["config"], "--dry-run"], check=True)
    else:
        main()
