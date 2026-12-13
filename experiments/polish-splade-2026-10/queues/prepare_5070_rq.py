"""Prepare release-priority R/Q metadata and configs; never download weights or use GPU."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now

MODELS = ['sdadas/polish-reranker-roberta-v3', 'BAAI/bge-reranker-v2-m3']


def model_metadata():
    from huggingface_hub import HfApi
    result = []
    for model in MODELS:
        info = HfApi().model_info(model, files_metadata=True)
        files = {f.rfilename: f for f in info.siblings}
        if 'model.safetensors' not in files:
            raise ValueError('Expected a single safetensors file for '+model)
        allowed = ['model.safetensors'] + [name for name in files if '/' not in name and
            name.endswith(('.json', '.txt', '.model'))]
        size = sum(files[name].size or 0 for name in allowed)
        result.append({'id': model, 'revision': info.sha, 'allow_patterns': allowed, 'download_bytes': size,
                       'requires_size_approval': size > 3_000_000_000, 'kind': 'cross_encoder'})
    return result


def main():
    import yaml
    path = ROOT / 'logs/mlm-rq-20261113-plan.json'
    plan = json.loads(path.read_text()) if path.exists() else {}
    metadata = plan.get('teachers') or model_metadata()
    base = yaml.safe_load((EXP / 'configs/next/5070/mlm-stage2-20261111-t1-b.yaml').read_text())
    specs = {}
    for tag, data in [('rr', 'R1-scored.jsonl'), ('faqR', 'base-plus-faqR-N.jsonl'), ('faqH', 'base-plus-faqH-N.jsonl')]:
        config = json.loads(json.dumps(base))
        config['runs_dir'] = 'runs/arm-rq-20261113-'+tag
        config['train_data'] = 'datasets/arms/rq-20261113/'+data
        output = EXP / f'configs/next/5070/rq-20261113-{tag}.yaml'
        output.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        specs[tag] = {'config': str(output), 'config_sha256': digest(output), 'data': str(ROOT/config['train_data'])}
    control = next(arm for arm in json.loads((EXP/'results/data/mlm-stage2-20261111.json').read_text())['arms'] if arm['tag']=='t1-b')
    plan.update(created_at=now(), teachers=metadata, configs=specs, control=control,
        faq_transfer=str(EXP/'results/data/faq-transfer-verified-20261113.json'),
        order=['R0','R1_if_gain_ge_1','faqR','faqH_if_selection_approved','resume_S1','S1_stage2'],
        base_rows=str(ROOT/'datasets/arms/n5-plus-kj-mined-tens400.jsonl'),
        r0_cache=str(ROOT/'cache/regimes/quantized_mlm-stage2-20261111-t1-b-bias0.15_tiny10'),
        memory_policy='No pagefile or .wslconfig changes; one GPU;18GB free before new job',
        disk_policy='Prepare; await free disk without deleting user data',
        max_model_download_bytes_without_approval=3_000_000_000)
    plan['Q_policy']='Equal-dose faqR-N vs faqH; length within2pp, domains<=3%; coverage descriptive; skip Q if N<5000; do not train FAQ20k'
    save_json(path, plan)
    print(json.dumps({'teachers': metadata, 'configs': specs, 'order': plan['order']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
