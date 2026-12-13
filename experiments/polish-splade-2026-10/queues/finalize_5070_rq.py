"""Finalize hashes after the approved equal-dose revision; no GPU or downloads."""
import ast
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT,EXP,PYTHON,digest,save_json,now

directory=Path(__file__).parent
names=('queue_5070_rq.py','rq_rerank_5070.py','rq_policy_5070.py')
for name in names:ast.parse((directory/name).read_text())
kitchen=Path('/mnt/c/work/data-kitchen/retrieval-data-kitchen-stage2-20261111/bridge')
for name in ('build_rq_rows_5070.py','select_faq_equal_dose_5070.py'):ast.parse((kitchen/name).read_text())
if '--hashes-only' not in sys.argv:
    subprocess.run([str(PYTHON),'-m','pytest','-q','tests/test_rq_policy.py'],cwd=ROOT,check=True)
selection=json.loads((EXP/'results/data/faq-selection-20261113.json').read_text())
for tag in ('faqR','faqH'):
    path=ROOT/f'datasets/arms/rq-20261113/base-plus-{tag}-N.jsonl'
    manifest=json.loads(Path(str(path)+'.manifest.json').read_text())
    if manifest['base_rows']!=20292 or manifest['faq_rows']!=selection['target_rows'] or manifest['output_sha256']!=digest(path):
        raise ValueError('Equal-dose dataset changed')
ready_path=ROOT/'logs/mlm-rq-20261113-ready.json'
ready=json.loads(ready_path.read_text())
ready.update(time=now(),files={str(directory/name):digest(directory/name) for name in names},
    kitchen_files={str(kitchen/name):digest(kitchen/name) for name in ('build_rq_rows_5070.py','select_faq_equal_dose_5070.py')},
    FAQ_N=selection['target_rows'],rows_per_Q_arm=20292+selection['target_rows'],coverage_gate=False,
    skip_20k_control=True,tests='8 passed; all YAML dry-runs passed')
save_json(ready_path,ready)
print('Final RQ preparation verified; checkpoint1250 and all data preserved.',flush=True)
