"""Read-only check that every source field survives in one target row with same id."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

BASE = Path('/mnt/c/work/translate-context-relevance-datasets')
OUT = Path('/mnt/c/work/embedder-training-v2/experiments/polish-splade-2026-10/results/data/translation-subsets-20261113.json')

def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).digest()

def check(target, sources):
    index = defaultdict(list)
    with target.open(encoding='utf-8-sig') as handle:
        for line in handle:
            row = json.loads(line)
            index[str(row.get('id'))].append({k: signature(v) for k,v in row.items()})
    results=[]
    for source in sources:
        total=missing=conflicts=0
        keys=defaultdict(int)
        with source.open(encoding='utf-8-sig') as handle:
            for line in handle:
                row=json.loads(line); total+=1
                matches=index.get(str(row.get('id')), [])
                if not matches: missing+=1; continue
                hashed={k:signature(v) for k,v in row.items()}
                if not any(all(candidate.get(k)==v for k,v in hashed.items()) for candidate in matches):
                    conflicts+=1
                    for k,v in hashed.items():
                        if not any(candidate.get(k)==v for candidate in matches): keys[k]+=1
        record={'source':str(source),'target':str(target),'rows':total,'missing_ids':missing,'conflicting_rows':conflicts,'conflicting_fields':dict(keys),'all_fields_preserved':total>0 and missing==0 and conflicts==0,'bytes':source.stat().st_size}
        results.append(record)
        print(json.dumps(record),flush=True)
    return results

results=[]
hot=BASE/'out_pl/hotpotqa'
results += check(hot/'qa_merged_outputs.jsonl', [p for p in sorted(hot.glob('*.jsonl')) if p.name!='qa_merged_outputs.jsonl'] + sorted((BASE/'backup_v2/hotpotqa').glob('*.jsonl')))
clarin=BASE/'out_pl/clarin-ms-marco'
results += check(clarin/'translated-filters-partial.jsonl',[clarin/'translated.jsonl',clarin/'translated.bad_answer_filter_rules.jsonl'])
OUT.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
