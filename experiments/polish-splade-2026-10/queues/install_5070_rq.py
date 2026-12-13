"""Validate the prepared priority queue and install it waiting on disk space."""
import ast
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT,EXP,PYTHON,digest,save_json,now


def main():
    directory=Path(__file__).parent
    for name in ('queue_5070_rq.py','rq_rerank_5070.py','rq_policy_5070.py','prepare_5070_rq.py'):
        ast.parse((directory/name).read_text())
    kitchen=Path('/mnt/c/work/data-kitchen/retrieval-data-kitchen-stage2-20261111/bridge')
    for name in ('build_rq_rows_5070.py','select_faq_hard_5070.py'):
        ast.parse((kitchen/name).read_text())
    subprocess.run([str(PYTHON),'-m','pytest','-q','tests/test_rq_policy.py'],cwd=ROOT,check=True)
    plan=json.loads((ROOT/'logs/mlm-rq-20261113-plan.json').read_text())
    for config in plan['configs'].values():
        subprocess.run([str(PYTHON),'-m','training.train','--config',config['config'],'--dry-run'],cwd=ROOT,check=True)
    # This is the only allowed initial Q dataset; faqH still needs its selection decision.
    selection=json.loads((EXP/'results/data/faq-selection-20261113.json').read_text())
    if not selection.get('skip_Q'):
        for action in ('faqR','faqH'):
            subprocess.run([str(PYTHON),str(kitchen/'build_rq_rows_5070.py'),str(ROOT),action],cwd=ROOT,check=True)
    units=Path.home()/'.config/systemd/user'
    (units/'splade-rq.service').write_text('\n'.join([
        '[Unit]','Description=SPLADE release priority RQ then resume preserved S1',
        '[Service]','Type=simple',f'WorkingDirectory={ROOT}',
        f'ExecStart={PYTHON} {directory}/queue_5070_rq.py',
        'Environment=WANDB_MODE=disabled','Environment=PYTHONUNBUFFERED=1','Environment=OMP_NUM_THREADS=2',
        'Environment=ORPHAN_GUARD_EXEMPT=1',
        'Environment=PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
        'Restart=on-failure','RestartSec=60','KillMode=control-group','TimeoutStopSec=60',
        f'StandardOutput=append:{ROOT}/logs/splade-rq.log',f'StandardError=append:{ROOT}/logs/splade-rq.log',
        '[Install]','WantedBy=default.target','']))
    save_json(ROOT/'logs/mlm-rq-20261113-ready.json',{'time':now(),
        'files':{str(directory/name):digest(directory/name) for name in
                 ('queue_5070_rq.py','rq_rerank_5070.py','rq_policy_5070.py')},
        'status':'validated; start only after disk budget is available',
        'Q_N':selection['target_rows'],'equal_dose':True,'Q_skipped':selection.get('skip_Q',False),
        'no_weight_download_yet':True})
    subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    subprocess.run(['systemctl','--user','enable','--now','splade-rq.service'],check=True)
    subprocess.run(['systemctl','--user','restart','splade-rq.service'],check=True)
    print('RQ installed; disk gate precedes model weights and GPU work.',flush=True)


if __name__=='__main__':main()
