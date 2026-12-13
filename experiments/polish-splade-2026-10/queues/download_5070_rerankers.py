"""Re-fetch explicitly authorized frozen R0 models; no GPU work."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT,save_json,now
from huggingface_hub import snapshot_download

plan=json.loads((ROOT/'logs/mlm-rq-20261113-plan.json').read_text())
models=[]
for definition in plan['teachers']:
    if definition['download_bytes']>3_000_000_000:
        raise ValueError('Unexpected model above approved individual size')
    path=snapshot_download(definition['id'],revision=definition['revision'],allow_patterns=definition['allow_patterns'])
    assert all((Path(path)/name).is_file() for name in definition['allow_patterns'])
    models.append(dict(id=definition['id'],revision=definition['revision'],snapshot=str(path)))
save_json(ROOT/'logs/reranker-20261114-teachers-ready.json',{'time':now(),'models':models,'authorization':'Explicit user approval 14 Nov; both models, total3.8GiB'})
