"""Read-only checkpoint inventory, byte-identical copies and merge schemas."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT,EXP,save_json,now,digest


def main():
    inventory=json.loads((EXP/'results/data/disk-inventory-20261113.json').read_text())
    result={'time':now(),'duplicates':[],'checkpoints':[],'translation_schemas':[],'filter_cache':[]}
    groups=defaultdict(list)
    for root in inventory['roots'].values():
        for record in root['large_files']:
            path=Path(record['path'])
            if path.suffix in ('.jsonl','.csv'):
                groups[record['bytes']].append(path)
            if root['root'].endswith('translate-context-relevance-datasets') and path.suffix in ('.jsonl','.csv'):
                with path.open(encoding='utf-8-sig') as handle:first=handle.readline()
                if path.suffix=='.jsonl':
                    try:
                        row=json.loads(first)
                        schema={key:(list(value.keys()) if isinstance(value,dict) else type(value).__name__) for key,value in row.items()}
                        result['translation_schemas'].append({'path':str(path),'keys':schema})
                    except (ValueError,TypeError):pass
        root_path=Path(root['root'])
        locations=[root_path/'runs'] if root_path==ROOT else [root_path/'cache',root_path/'runs']
        if 'translate-context-relevance' in str(root_path):continue
        for location in locations:
            if not location.exists():continue
            for state_path in location.rglob('trainer_state.json'):
                try:
                    state=json.loads(state_path.read_text())
                    directory=state_path.parent
                    if not directory.name.startswith(('checkpoint-','epoch-','frac-')):continue
                    files=[p for p in directory.rglob('*') if p.is_file() and not p.is_symlink()]
                    result['checkpoints'].append({'path':str(directory),'bytes':sum(p.stat().st_size for p in files),
                        'step':state.get('global_step'),'max_steps':state.get('max_steps'),'epoch':state.get('epoch'),
                        'optimizer_bytes':(directory/'optimizer.pt').stat().st_size if (directory/'optimizer.pt').exists() else 0,
                        'scaler':(directory/'followup-amp-scaler.pt').exists(),
                        'run_final_exists':(directory.parent/'final/model.safetensors').exists() or
                            (directory.parent.parent/'final/model.safetensors').exists()})
                except (OSError,ValueError):continue
    for size,paths in groups.items():
        if len(paths)<2:continue
        by_hash=defaultdict(list)
        for path in paths:
            by_hash[digest(path)].append(str(path))
        result['duplicates'] += [{'bytes_each':size,'sha256':sha,'paths':paths} for sha,paths in by_hash.items() if len(paths)>1]
    for directory in (ROOT/'cache/filtered_datasets').iterdir():
        if not directory.is_dir():continue
        for path in directory.glob('*.json'):
            if path.stat().st_size>2_000_000:continue
            result['filter_cache'].append({'directory':str(directory),'metadata_file':str(path),'metadata':json.loads(path.read_text())})
    save_json(EXP/'results/data/disk-details-20261113.json',result)
    print(json.dumps({'checkpoints':len(result['checkpoints']),'duplicate_groups':result['duplicates'],
        'schemas':result['translation_schemas'][:10]},indent=2),flush=True)


if __name__=='__main__':main()
