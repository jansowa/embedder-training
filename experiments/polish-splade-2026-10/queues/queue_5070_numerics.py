"""Keep fatal checks while allowing a verified AMP overflow with a skipped update."""
import math
from pathlib import Path

SCALER_FILE = 'followup-amp-scaler.pt'


def save_scaler(scaler, checkpoint: Path):
    if scaler is None or not checkpoint.is_dir():
        return
    import torch
    path = checkpoint / SCALER_FILE
    temporary = path.with_suffix('.pt.tmp')
    torch.save(scaler.state_dict(), temporary)
    temporary.replace(path)


def restore_scaler(scaler, checkpoint: Path):
    path = checkpoint / SCALER_FILE
    if scaler is None or not path.exists():
        return False
    import torch
    scaler.load_state_dict(torch.load(path, map_location='cpu', weights_only=False))
    return True


def validate_log(logs, *, step_was_skipped, parameters_finite):
    for key in ('loss', 'base_loss'):
        if key in logs and not math.isfinite(float(logs[key])):
            raise RuntimeError('Non-finite ' + key)
    if 'grad_norm' not in logs or math.isfinite(float(logs['grad_norm'])):
        return False
    if not step_was_skipped:
        raise RuntimeError('Non-finite gradient without a verified skipped AMP update')
    if not parameters_finite():
        raise RuntimeError('Non-finite model weights after AMP overflow')
    return True
