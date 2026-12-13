"""Verify real progress beyond the failing update and persistence of the AMP state."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, save_json, now, digest


def main():
    import torch
    import queue_5070_followup as f
    runs = list((f.CACHE / 's1').glob('**/resolved_config.yaml'))
    run = runs[0].parent
    history = [json.loads(line) for line in (run / 'followup-telemetry.jsonl').read_text().splitlines()]
    good = [row for row in history if row['step'] >= 750 and
            all(math.isfinite(float(row['metrics'][key])) for key in ('loss', 'base_loss', 'grad_norm'))]
    if not good:
        print('Waiting for finite telemetry at step >=750', flush=True)
        raise SystemExit(3)
    checkpoints = sorted(run.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
    checkpoint = checkpoints[-1]
    scaler = torch.load(checkpoint / 'followup-amp-scaler.pt', map_location='cpu', weights_only=False)
    inputs = json.loads((ROOT / 'logs/mlm-followup-20261111-s1-inputs.json').read_text())
    if digest(Path(inputs['config'])) != inputs['config_sha256']:
        raise ValueError('Original S1 config changed')
    record = {'time': now(), 'finite_progress': good[-1], 'checkpoint': str(checkpoint),
              'amp_scaler': scaler, 'recipe_config_sha256': inputs['config_sha256'],
              'recipe_unchanged': True, 'source_sha256': {name: digest(Path(__file__).with_name(name)) for name in
                ('queue_5070_followup.py', 'queue_5070_numerics.py', 'queue_5070_d_s1.py')}}
    save_json(EXP / 'results/data/mlm-s1-recovery-verified-20261113.json', record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
