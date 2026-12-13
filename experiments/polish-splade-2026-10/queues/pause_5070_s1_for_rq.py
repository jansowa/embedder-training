"""Audit the saved quarter and stop S1 only after its requested measurements."""
import json
import math
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, save_json, now, digest


def main():
    import torch
    from queue_5070_p1_service import intact_checkpoint
    segment = json.loads((ROOT / 'logs/mlm-followup-20261111-s1-segment.json').read_text())
    checkpoint = ROOT / segment['checkpoint']
    intact_checkpoint(checkpoint, max_steps=5000)
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    if state['global_step'] != 1250 or state['max_steps'] != 5000 or abs(state['epoch']-.25) > 1e-9:
        raise ValueError('Unexpected S1 data position or schedule length')
    frozen = json.loads((ROOT / 'logs/mlm-followup-20261111-s1-inputs.json').read_text())
    if json.loads((checkpoint / 'followup-inputs.json').read_text()) != frozen:
        raise ValueError('Resume provenance mismatch')
    if digest(Path(frozen['config'])) != frozen['config_sha256']:
        raise ValueError('S1 recipe changed')
    scheduler = torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=False)
    scaler = torch.load(checkpoint / 'followup-amp-scaler.pt', map_location='cpu', weights_only=False)
    optimizer = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=False)
    for values in optimizer['state'].values():
        if any(not torch.isfinite(value).all() for value in values.values() if isinstance(value, torch.Tensor)):
            raise ValueError('Nonfinite optimizer state')
    if not (checkpoint / 'rng_state.pth').is_file() or not scaler['scale'] > 0:
        raise ValueError('Missing RNG or AMP state')
    record = {'time': now(), 'status': 'checkpoint_verified_waiting_quarter_measurements',
              'checkpoint': str(checkpoint), 'global_step': 1250, 'max_steps': 5000, 'epoch': .25,
              'scheduler_state': scheduler, 'amp_scaler': scaler, 'recipe_config_sha256': frozen['config_sha256'],
              'resume': 'same optimizer, RNG/data position, controller and total 5000-step LR schedule; no new warmup',
              'sequence': ['R0', 'R1_if_adopted', 'faqR', 'faqH', 'resume_S1', 'S1_stage2'],
              'disk_policy': 'prepare and wait for required free space; delete nothing'}
    path = ROOT / 'logs/mlm-rq-priority-20261113.json'
    save_json(path, record)
    quarter = EXP / 'results/data/mlm-followup-20261111-s1-s1250.json'
    while not quarter.exists():
        time.sleep(.1)
    measured = json.loads(quarter.read_text())
    if not all(key in measured for key in ('density', 'tiny10', 'cost')):
        raise ValueError('Incomplete quarter measurement')
    subprocess.run(['systemctl', '--user', 'disable', '--now', 'splade-d-s1.service', 'splade-d-boundary.service'], check=True)
    record.update(status='S1_suspended_at_1250_for_RQ', paused_at=now(), quarter_measurement=str(quarter),
                  quarter=measured, controller='already enabled from S1 start; preserve unchanged')
    save_json(path, record)
    save_json(ROOT / 'logs/mlm-followup-20261111-state.json', {
        'status': 'waiting_RQ_preparation_and_disk', 'time': now(), 'S1_checkpoint': str(checkpoint),
        'next': 'R0 -> conditional R1 -> faqR -> faqH -> resume S1 -> stage2', 'audit': str(path)})
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
