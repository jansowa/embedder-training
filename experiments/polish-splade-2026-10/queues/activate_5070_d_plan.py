"""Switch supervisors only after the complete mined pilot; never interrupt its arm."""
import json
from pathlib import Path
import subprocess
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, save_json, now, digest


def main():
    result = EXP / 'results/data/mlm-followup-20261111.json'
    state = ROOT / 'logs/mlm-d-plan-20261112-boundary.json'
    while True:
        data = json.loads(result.read_text())
        if 'mined' in data:
            arm = data['mined']
            if all(k in arm for k in ('tiny10', 'heldout8', 'cost')):
                break
        save_json(state, {'status': 'waiting_complete_mined_pilot', 'time': now()})
        time.sleep(0.1)
    if (ROOT / 'logs/mlm-followup-20261111-s1-inputs.json').exists():
        raise RuntimeError('S1 already frozen: do not change its recipe')
    subprocess.run(['systemctl', '--user', 'disable', '--now', 'splade-query-replan.service',
                    'splade-query-boundary.service'], check=True)
    while not (ROOT / 'logs/mlm-d-plan-20261112-ready.json').exists():
        save_json(state, {'status': 'pilot_complete_waiting_validated_d_plan', 'time': now()})
        time.sleep(3)
    ready = json.loads((ROOT / 'logs/mlm-d-plan-20261112-ready.json').read_text())
    for path, expected in ready['files'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Validated D/S1 code changed: ' + path)
    if digest(Path(ready['kitchen'])) != ready['kitchen_sha256']:
        raise ValueError('Validated top60 adapter changed')
    subprocess.run(['systemctl', '--user', 'enable', '--now', 'splade-d-s1.service'], check=True)
    save_json(state, {'status': 'activated', 'time': now(), 'next': 'D -> S1 -> unchanged T1 stage2'})


if __name__ == '__main__':
    main()
