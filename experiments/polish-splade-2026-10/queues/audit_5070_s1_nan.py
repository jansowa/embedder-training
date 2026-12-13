"""Read-only CPU audit of the last resumable S1 weights, optimizer and AMP scaler."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, save_json, now


def main():
    import torch
    from safetensors.torch import load_file
    import queue_5070_followup as f
    expected = json.loads((ROOT / 'logs/mlm-followup-20261111-s1-inputs.json').read_text())
    target = f.CACHE / 's1'
    configs = list(target.glob('**/resolved_config.yaml'))
    checkpoint = f.checkpoints(configs[0].parent, expected)
    weights = load_file(str(checkpoint / 'model.safetensors'))
    bad_weights = [key for key, value in weights.items() if not torch.isfinite(value).all()]
    optimizer = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=False)
    bad_optimizer = []
    for key, values in optimizer['state'].items():
        for name, value in values.items():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                bad_optimizer.append([key, name])
    scaler_path = checkpoint / 'scaler.pt'
    scaler = torch.load(scaler_path, map_location='cpu', weights_only=False) if scaler_path.exists() else None
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    import inspect
    from accelerate.optimizer import AcceleratedOptimizer
    from transformers import Trainer
    result = {'time': now(), 'checkpoint': str(checkpoint), 'step': state['global_step'],
              'bad_weights': bad_weights, 'bad_optimizer': bad_optimizer, 'scaler': scaler,
              'last_history': state['log_history'][-3:],
              'accelerate_skip_implementation': inspect.getsource(AcceleratedOptimizer.step_was_skipped.fget)}
    args = torch.load(checkpoint / 'training_args.bin', map_location='cpu', weights_only=False)
    result['precision_args'] = {name: getattr(args, name, None) for name in ('fp16', 'bf16', 'half_precision_backend', 'fp16_opt_level', 'max_grad_norm')}
    result['files'] = [path.name for path in checkpoint.iterdir()]
    save_json(EXP / 'results/data/mlm-s1-nan-audit-20261113.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
