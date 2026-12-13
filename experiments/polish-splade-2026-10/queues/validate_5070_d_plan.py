"""Validate CPU-only preparation and arm the deferred D/S1 supervisor."""
import ast
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, save_json, now
sys.path.insert(0, str(ROOT))


def main():
    queue = Path(__file__).parent
    names = ['activate_5070_d_plan.py', 'queue_5070_d_s1.py', 'queue_5070_s1_worker.py',
             'diagnose_5070_expansion.py', 'prepare_5070_d_s1.py']
    for name in names:
        ast.parse((queue / name).read_text())
    kitchen = Path('/mnt/c/work/data-kitchen/retrieval-data-kitchen-stage2-20261111/bridge/mine_s1_top60_5070.py')
    ast.parse(kitchen.read_text())
    subprocess.run([str(PYTHON), '-m', 'pytest', '-q', 'tests/test_d_s1_plan.py',
                    'tests/test_followup_queue.py::test_templates_match_p0_except_authorized_data_and_s1_schedule'],
                   cwd=ROOT, check=True)
    record = json.loads((ROOT / 'logs/mlm-d-plan-20261112-controller.json').read_text())
    if digest(Path(record['sample'])) != record['sample_sha256']:
        raise ValueError('Controller sample changed')
    subprocess.run([str(PYTHON), '-m', 'training.train', '--config',
                   str(EXP / 'configs/next/5070/mlm-followup-20261111-s1.yaml'), '--dry-run'], cwd=ROOT, check=True)
    from diagnose_5070_expansion import frozen_sample, SAMPLE
    sample = frozen_sample()
    if len(sample['documents']) != 5000 or not sample['queries']:
        raise ValueError('Incomplete diagnostic sample')
    save_json(ROOT / 'logs/mlm-d-plan-20261112-ready.json', {
        'time': now(), 'files': {str(queue / name): digest(queue / name) for name in names},
        'kitchen': str(kitchen), 'kitchen_sha256': digest(kitchen), 'controller': record,
        'diagnostic_sample': str(SAMPLE), 'diagnostic_sample_sha256': digest(SAMPLE),
        'diagnostic_queries': len(sample['queries']), 'diagnostic_documents': len(sample['documents']),
        'F2': 'design only, no launch authorization', 'host_memory_configuration': 'unchanged'})
    print('D/S1 plan validated and ready; waits for complete mined pilot.', flush=True)


if __name__ == '__main__':
    main()
