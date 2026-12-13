"""Remove the four groups explicitly approved on 2026-11-28; retain results."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

R = Path('/mnt/c/work/embedder-training-v2')
W = Path('/home/jsowa/work/embedder-training-5070')
audit = R / 'logs/fact20-space-cleanup-20261128.json'

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    # Reject an active benchmark/training worker; idle queue controllers are allowed.
    processes = subprocess.check_output(['ps', '-eo', 'pid,args'], text=True)
    for line in processes.splitlines():
        if any(s in line for s in ('run_benchmark.py', 'train_124m_worker', '-m training.train', 'io.anserini')):
            raise RuntimeError('Active worker: ' + line)
    targets = []
    protected = {}
    for arm, scopes in {'cycle-1':['tiny10'], 'cycle-2':['tiny10'], 'dose3':['tiny10','heldout8','heldout2_treccovid']}.items():
        for scope in scopes:
            parent = W / 'cache/long-msmarco-124m-20261119' / arm / 'measure' / scope
            result = parent / 'results.json'
            assert json.loads(result.read_text())['results']
            for f in parent.glob('*.json'):
                protected[str(f)] = sha(f)
            targets.append(parent / 'cache')
    old = W / 'third_party/pirb/cache'
    # Preserve every file outside model-level generated docs/ and lucene_index*.
    for task in old.iterdir():
        if not task.is_dir() or task.is_symlink():
            continue
        for model in task.iterdir():
            if not model.is_dir() or model.is_symlink() or not model.name.startswith('_'):
                continue
            for p in model.iterdir():
                if p.is_dir() and not p.is_symlink() and (p.name == 'docs' or p.name == 'lucene_index' or p.name.startswith('lucene_index.tmp-')):
                    targets.append(p)
    for f in old.rglob('*.json'):
        if not any(f.is_relative_to(t) for t in targets):
            protected[str(f)] = sha(f)
    archives = [R/'datasets/transfer/transfer-5070-20261114.tar', R/'transfer/transfer-5070-20261128-fact20.tar']
    expected = ['d1da2c1699fdb43ccea38afd3be9cf1766bd941b37548c8b1c2cfd7f2436f0e7', 'd6e4355360f29f0f47859115acd1fa2a7c1806694af04d06dd78e573ac1c400c']
    for p, h in zip(archives, expected):
        assert sha(p) == h
    records = []
    for p in targets:
        assert p.resolve() == p and p.is_relative_to(W) and not p.is_symlink(), p
        assert p.name in ('cache','docs','lucene_index') or p.name.startswith('lucene_index.tmp-'), p
        size = sum((Path(d)/n).stat().st_size for d, _, names in os.walk(p) for n in names if not (Path(d)/n).is_symlink()) if p.exists() else 0
        records.append({'path':str(p), 'bytes':size, 'deleted':False})
    records += [{'path':str(p), 'bytes':p.stat().st_size, 'deleted':False} for p in archives]
    data = {'authorization':'User explicitly approved four listed groups and WSL compaction, 2026-11-28', 'records':records, 'protected_sha256':protected}
    audit.write_text(json.dumps(data, indent=2))
    for p, row in zip(targets + archives, records):
        if p.is_dir():
            shutil.rmtree(p)
        else:
            assert p in archives and p.resolve() == p and p.is_relative_to(R)
            p.unlink()
        row['deleted'] = True
        audit.write_text(json.dumps(data, indent=2))
    assert all(sha(Path(p)) == h for p,h in protected.items())
    data['protected_verified'] = True
    audit.write_text(json.dumps(data, indent=2))
    print(json.dumps({'deleted_bytes':sum(r['bytes'] for r in records), 'protected_files':len(protected), 'audit':str(audit)}))

if __name__ == '__main__':
    main()
