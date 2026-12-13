"""User-approved two C0 cache directories, only after both complete evaluations."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

ROOT=Path('/mnt/c/work/embedder-training-v2')
WSL=Path('/home/jsowa/work/embedder-training-5070')
EXP=ROOT/'experiments/polish-splade-2026-10'
RECORD=EXP/'results/data/c0-completed-cache-cleanup-20261114.json'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    if RECORD.exists() and json.loads(RECORD.read_text()).get('verified'):return
    result=EXP/'results/data/reranker-C0-R2-20261114.json'
    while True:
        priority=json.loads((ROOT/'logs/release-benchmarks-priority-20261114.json').read_text())
        if priority.get('user_stop'):return
        data=json.loads(result.read_text())
        if 'C0' in data:break
        time.sleep(20)
    protected=[];targets=[]
    for taskset,count in [('tiny10',10),('heldout8',8)]:
        directory=WSL/'cache/reranker-eval-20261114/rq-c0-bias0.15'/taskset
        p=directory/'cache'
        normalized=Path(data['C0'][taskset]['file']);scores=json.loads(normalized.read_text())
        assert scores['n_tasks']==count and len(scores['tasks'])==count
        assert all(math.isfinite(v) for v in scores['tasks'].values())
        assert abs(sum(scores['tasks'].values())/count-data['C0'][taskset]['score'])<1e-8
        for f in [normalized,directory/'results.json',directory/'models.json']:
            json.loads(f.read_text());protected.append(dict(path=str(f),sha256=sha(f)))
        assert p.resolve()==p and WSL.resolve() in p.parents and not p.is_symlink(),str(p)
        if not p.exists():continue
        assert p.is_dir()
        size=0
        for d,subdirs,files in os.walk(p,followlinks=False):
            for name in files:
                f=Path(d)/name
                if not f.is_symlink():size+=f.stat().st_size
        targets.append(dict(path=str(p),bytes=size))
    final=json.loads((ROOT/'logs/mlm-followup-20261111-rq-c0-training.json').read_text())
    model=Path(final['final'])/'model.safetensors'
    assert final['completed'] and sha(model)==final['final_sha256']
    protected.append(dict(path=str(model),sha256=final['final_sha256']))
    record=dict(authorized_by='User explicitly approved both completed C0 cache directories, 2026-11-14',targets=targets,protected=protected,deleted=[])
    RECORD.write_text(json.dumps(record,indent=2))
    for row in targets:
        p=Path(row['path']);assert p.resolve()==p and WSL in p.parents and not p.is_symlink()
        shutil.rmtree(p);record['deleted'].append(row);RECORD.write_text(json.dumps(record,indent=2))
    for row in protected:assert sha(Path(row['path']))==row['sha256']
    assert all(not Path(row['path']).exists() for row in targets)
    record.update(verified=True,deleted_bytes=sum(row['bytes'] for row in targets));RECORD.write_text(json.dumps(record,indent=2))
    print('Verified authorized C0 cleanup: %.3f GiB; results, configs, final unchanged.'%(record['deleted_bytes']/2**30),flush=True)


if __name__=='__main__':main()
