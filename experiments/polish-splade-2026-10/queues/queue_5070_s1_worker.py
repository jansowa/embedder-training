"""Worker adapter: fixed historical controller sample, otherwise original worker/resume."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--tag', required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.tag == 's1':
        diagnostic = json.loads((EXP / 'results/data/mlm-diagnostic-20261112.json').read_text())
        if diagnostic['status'] != 'completed':
            raise ValueError('D must finish before S1')
        record = json.loads((ROOT / 'logs/mlm-d-plan-20261112-controller.json').read_text())
        path = Path(record['sample'])
        if digest(path) != record['sample_sha256']:
            raise ValueError('Frozen controller sample changed')
        texts = json.loads(path.read_text())['texts']
        from training.backends import sentence_transformers_backend as backend
        original = backend.build_regularizer_control_callback
        def fixed_sample(*a, **kw):
            callback = original(*a, **kw)
            if callback is None or len(texts) != 256:
                raise ValueError('Historical controller or sample missing')
            callback.document_texts = texts
            print('[S1] Restored original A controller sample: ' + record['sample_sha256'], flush=True)
            return callback
        backend.build_regularizer_control_callback = fixed_sample
    import queue_5070_followup as f
    raise SystemExit(f.worker(args.tag, args.resume))


if __name__ == '__main__':
    main()
