"""Replay from the verified checkpoint, preserving the fatal guard, to audit AMP skip."""
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, save_json, now
sys.path.insert(0, str(ROOT))


def main():
    import fcntl
    import torch
    import queue_5070_followup as f
    import queue_5070_s1_worker as worker
    os.chdir(ROOT)
    os.environ.update(WANDB_MODE='disabled', ORPHAN_GUARD_EXEMPT='1', OMP_NUM_THREADS='2',
                      MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    original_attach = f.attach_checkpoint_observer
    def attach(cls):
        original = cls.on_log
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and not math.isfinite(float(logs.get('grad_norm', 0))):
                optimizer = kwargs.get('optimizer')
                scaler = getattr(optimizer, 'scaler', None)
                model = kwargs['model']
                bad = [name for name, value in model.named_parameters() if not torch.isfinite(value).all()]
                record = {'time': now(), 'step': state.global_step, 'logs': logs,
                          'optimizer_type': type(optimizer).__name__,
                          'step_was_skipped': getattr(optimizer, 'step_was_skipped', None),
                          'scaler': scaler.state_dict() if scaler else None, 'bad_weights': bad,
                          'fp16_argument': args.fp16, 'bf16_argument': args.bf16}
                save_json(EXP / 'results/data/mlm-s1-nan-probe-20261113.json', record)
                print('S1 NUMERICS PROBE: ' + json.dumps(record), flush=True)
            return original(self, args, state, control, logs=logs, **kwargs)
        cls.on_log = on_log
        original_attach(cls)
    f.attach_checkpoint_observer = attach
    checkpoint = json.loads((EXP / 'results/data/mlm-s1-nan-audit-20261113.json').read_text())['checkpoint']
    with (ROOT / 'logs/gpu_5070.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.argv = ['worker', '--worker', '--tag', 's1', '--resume', checkpoint]
        worker.main()


if __name__ == '__main__':
    main()
