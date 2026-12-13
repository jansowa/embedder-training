"""Freeze the public reference plan and install a waiting evaluation-only service."""
import ast
import copy
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, save_json, now


def main():
    directory=Path(__file__).parent
    for name in ('diagnose_5070_expansion.py','queue_5070_release_reference.py'):
        ast.parse((directory/name).read_text())
    subprocess.run([str(PYTHON),'-m','pytest','-q','tests/test_5070_release_reference.py'],cwd=ROOT,check=True)
    sys.path.insert(0,str(ROOT/'third_party/pirb'))
    from data import Benchmark
    canonical=ROOT/'third_party/pirb/config/benchmarks/pirb-without-private.json'
    public=EXP/'configs/benchmarks/pirb-public-20261113.json'
    public.parent.mkdir(parents=True,exist_ok=True)
    if public.exists() and public.read_bytes()!=canonical.read_bytes():
        raise ValueError('Existing public config differs from canonical task set')
    public.write_bytes(canonical.read_bytes())
    definitions=json.loads(public.read_text())
    groups={}; ids=[]; missing=[]
    tasks=Benchmark.from_config(str(public)).tasks
    for definition,task in zip(definitions,tasks):
        ids.append(task.task_id)
        name=task.task_cache_name()
        passages=Path(task.passages_path(str(ROOT/'third_party/pirb/data')))
        queries=Path(task.queries_path(str(ROOT/'third_party/pirb/data')))
        for path in (passages,queries):
            if not path.exists():missing.append(str(path))
        group=groups.setdefault(name,{'name':name,'tasks':[],'definitions':[],
            'passages':str(passages),'passages_bytes':passages.stat().st_size if passages.exists() else 8_000_000_000})
        group['tasks'].append(task.task_id);group['definitions'].append(copy.deepcopy(definition))
    if len(ids)!=32 or len(set(ids))!=32:
        raise ValueError('Public task set must contain exactly32 unique tasks')
    if missing:
        raise ValueError('Public benchmark data missing; prepare explicitly before scheduling: '+json.dumps(sorted(set(missing))))
    source=Path(json.loads((ROOT/'logs/mlm-stage2-20261111-manifest.json').read_text())['specs']['t1-b']['start'])
    if digest(source/'model.safetensors')!='44437ac9a160841865cfe090536f0d2f73f74c39c388e45d164bc06645ac9dbf':
        raise ValueError('Original Hub source changed')
    plan={'prepared_at':now(),'public_config':str(public),'canonical_config':str(canonical),
          'public_config_sha256':digest(public),'task_ids':ids,'groups':list(groups.values()),
          'source':str(source),'source_sha256':digest(source/'model.safetensors'),
          'regime':'quantized','scope':'full','max_seq_length':512,'dtype':'fp16',
          'versions':{name:version(name) for name in ('torch','transformers','pyserini')},
          'code_hashes':{str(directory/name):digest(directory/name) for name in
                ('diagnose_5070_expansion.py','queue_5070_release_reference.py')},
          'benchmark_code_hashes':{str(ROOT/name):digest(ROOT/name) for name in
                ('third_party/pirb/run_benchmark.py','third_party/pirb/data.py','third_party/pirb/search/splade.py','scripts/run_pirb.py')},
          'dependency':'mlm-query-replan-20261112.json status=completed; S1 and post-S1 stage2 finals verified by D',
          'order':['D q0/S1-final/S1-stage2','S1 stage2 cost comparison','original polish-splade32tasks','BM25 if missing','F2 report only'],
          'no_training':True,'no_automatic_cleanup':True,'F2_design':str(EXP/'docs/F2-DESIGN-5070-2026-11-13.md')}
    save_json(ROOT/'logs/release-reference-20261113-plan.json',plan)
    units=Path.home()/'.config/systemd/user';units.mkdir(parents=True,exist_ok=True)
    unit=units/'splade-release-reference.service'
    unit.write_text('\n'.join(['[Unit]','Description=SPLADE post-S1 diagnostics and release reference only',
        '[Service]','Type=simple',f'WorkingDirectory={ROOT}',
        f'ExecStart={PYTHON} {directory}/queue_5070_release_reference.py',
        'Environment=WANDB_MODE=disabled','Environment=PYTHONUNBUFFERED=1','Environment=ORPHAN_GUARD_EXEMPT=1',
        'Environment=OMP_NUM_THREADS=2','Environment=MKL_NUM_THREADS=2',
        'Environment=PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
        'Restart=on-failure','RestartSec=60','KillMode=control-group','TimeoutStopSec=60',
        f'StandardOutput=append:{ROOT}/logs/splade-release-reference.log',
        f'StandardError=append:{ROOT}/logs/splade-release-reference.log',
        '[Install]','WantedBy=default.target','']))
    subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    subprocess.run(['systemctl','--user','enable','--now','splade-release-reference.service'],check=True)
    print(json.dumps({'unit':str(unit),'public_tasks':len(ids),'corpus_groups':len(groups),'status':'installed; waiting for S1 stage2 completion; no GPU job started','no_new_training':True},indent=2),flush=True)


if __name__=='__main__':main()
