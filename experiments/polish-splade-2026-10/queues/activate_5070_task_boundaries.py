"""Load the new boundary policy only after the currently running heldout finishes."""
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, save_json, digest, now
from queue_5070_release_reference import extract_scores

raw=ROOT/'cache/release-reference-20261113/s1-costmatch-eval-heldout8/results.json'
sys.path.insert(0,str(ROOT/'third_party/pirb'))
from data import Benchmark
expected=[t.task_id for t in Benchmark.from_config(str(ROOT/'configs/pirb_tasks/heldout8.json')).tasks]
while True:
    try:
        extract_scores(json.loads(raw.read_text()),expected)
        break
    except (OSError,ValueError,KeyError):
        time.sleep(2)
plan_path=ROOT/'logs/release-reference-20261113-plan.json'
plan=json.loads(plan_path.read_text())
script=Path(__file__).with_name('queue_5070_release_reference.py')
plan['code_hashes'][str(script)]=digest(script)
plan.update(priority_policy='finish current individual task, persist scores, release GPU lock; resume skips completed tasks',
            release_package='release-20261113: full model, static table, full-model ONNX; no ALBERT',
            no_training_before_release='2026-11-26')
save_json(plan_path,plan)
subprocess.run(['systemctl','--user','restart','splade-release-reference.service'],check=True)
save_json(ROOT/'logs/release-reference-boundary-policy-activated.json',{'time':now(),'heldout_preserved':str(raw),'policy':'task boundaries','no_training':True})
