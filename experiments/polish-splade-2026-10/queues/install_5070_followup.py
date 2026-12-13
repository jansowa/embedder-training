"""Validate and install the authorized follow-up queues without touching active training."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest
from queue_5070_followup import PREFIX, STATE, MANIFEST, CACHE, DATA, KITCHEN, prepare_templates


def main(args):
    os.chdir(ROOT)
    if args.status:
        for name in ("splade-teacher-pilots.service", "splade-stage2.service", "splade-followup-prepare.service", "splade-followup.service"):
            subprocess.run(["systemctl", "--user", "status", name, "--no-pager"])
        for name in (STATE, ROOT / f"logs/{PREFIX}-prepare-state.json", ROOT / "logs/mlm-stage2-20261111-state.json"):
            print(str(name), name.read_text() if name.exists() else "missing")
        print("C free bytes", shutil.disk_usage("/mnt/c").free)
        return
    if args.reload_waiting:
        if json.loads(STATE.read_text())["status"] != "waiting_t1":
            raise ValueError("Refusing to reload an active GPU worker")
        subprocess.run(["systemctl", "--user", "restart", "splade-followup.service"], check=True)
        subprocess.run(["systemctl", "--user", "status", "splade-followup.service", "--no-pager"], check=True)
        return
    if args.recover_services:
        from queue_5070_resume_paths import resume_cli_path
        import yaml
        from training.run_metadata import verify_resume_metadata
        from training.train import _apply_resume_to_configs
        from training.config_grid import expand_config_grid
        pilot = json.loads((ROOT / "datasets/arms/mlm-next-days-20261110/teacher-pilots.json").read_text())
        config = yaml.safe_load(Path(pilot["specs"]["p1-soup-v12"]["config"]).read_text())
        run = next((ROOT / "cache/mlm-teacher-pilots-20261111/p1-soup-v12").glob("**/resolved_config.yaml")).parent
        from queue_5070_teacher_pilots import find_checkpoint
        provenance = {"start": pilot["start"], "config_sha256": pilot["specs"]["p1-soup-v12"]["config_sha256"], "data_sha256": pilot["specs"]["p1-soup-v12"]["data_sha256"]}
        checkpoint, checkpoint_state = find_checkpoint(run, provenance)
        argument = resume_cli_path(checkpoint)
        configs = expand_config_grid(config, backend="sentence-transformers", training_type="splade", resume=True)
        _apply_resume_to_configs(configs, "sentence-transformers", str(argument))
        verify_resume_metadata(run, configs[0])
        print(json.dumps({"validated_resume_step": checkpoint_state["global_step"], "checkpoint_argument": str(argument), "original_metadata_verified": True}))
        # Do not interrupt a worker that has already recovered by itself.
        active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "splade-teacher-pilots.service"]).returncode == 0
        subprocess.run(["systemctl", "--user", "reset-failed", "splade-teacher-pilots.service", "splade-stage2.service"], check=True)
        if not active:
            subprocess.run(["systemctl", "--user", "start", "splade-teacher-pilots.service"], check=True)
        subprocess.run(["systemctl", "--user", "restart", "splade-stage2.service"], check=True)
        return
    source = ROOT / "datasets/transfer/stage2-20261111/kitchen/bridge"
    KITCHEN.mkdir(parents=True, exist_ok=True)
    for name in ("followup_rows_5070.py", "mine_own_pool_sharded_5070.py", "score_followup_5070.py"):
        target = KITCHEN / name
        if target.exists() and digest(target) != digest(source / name):
            raise ValueError(f"Working kitchen helper changed: {target}")
        if not target.exists():
            shutil.copy2(source / name, target)
    manifest = prepare_templates()
    subprocess.run([str(PYTHON), "-m", "pytest", "-q", "tests/test_followup_queue.py", "tests/test_stage2_queue.py", "tests/test_teacher_pilots_queue.py", "tests/test_5070_resume_paths.py"], check=True)
    for spec in manifest["specs"].values():
        subprocess.run([str(PYTHON), "-m", "training.train", "--config", spec["config"], "--dry-run"], check=True)
    if args.validate_only:
        print("Follow-up checks passed; no services changed")
        return
    unit_root = Path.home() / ".config/systemd/user"
    for unit, extra in (("splade-followup-prepare.service", " --prepare-data"), ("splade-followup.service", "")):
        service = f"""[Unit]
Description=SPLADE authorized follow-up {'CPU data preparation' if extra else 'pilots 3/3b and conditional S1'}
StartLimitIntervalSec=1800
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory={ROOT}
ExecStart={PYTHON} {Path(__file__).with_name('queue_5070_followup.py')}{extra}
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
    subprocess.run(["systemctl", "--user", "enable", "--now", "splade-followup-prepare.service", "splade-followup.service"], check=True)
    for unit in ("splade-followup-prepare.service", "splade-followup.service"):
        subprocess.run(["systemctl", "--user", "status", unit, "--no-pager"], check=True)
    print(json.dumps({"manifest": str(MANIFEST), "state": str(STATE), "data": str(DATA), "cache": str(CACHE)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--reload-waiting", action="store_true")
    parser.add_argument("--recover-services", action="store_true")
    main(parser.parse_args())
