"""CPU preparation: recover A's exact controller sample and freeze future S1 recipe."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now
sys.path.insert(0, str(ROOT))

SAMPLE = ROOT / 'logs/mlm-d-plan-20261112-controller-sample.json'


def candidates(path):
    for kind in ('positive', 'negative'):
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                positives = row['pos'] if isinstance(row['pos'], list) else [row['pos']]
                if kind == 'positive':
                    yield from positives
                else:
                    for _ in positives:
                        yield from row['neg'][:10]


def recover_sample(source, size=256):
    seen = set()
    for text in candidates(source):
        seen.add(hashlib.sha256(text.encode()).digest())
    count = len(seen)
    del seen
    targets = set(range(count)) if count <= size else {round(i * (count - 1) / (size - 1)) for i in range(size)}
    seen, selected = set(), []
    for text in candidates(source):
        key = hashlib.sha256(text.encode()).digest()
        if key in seen:
            continue
        position = len(seen)
        seen.add(key)
        if position in targets:
            selected.append(text)
        if len(selected) == min(size, count):
            break
    return selected, count


def main():
    import yaml
    from training.backends.sentence_transformers_backend import _resolve_train_data_sources
    if (ROOT / 'logs/mlm-followup-20261111-s1-inputs.json').exists():
        raise RuntimeError('S1 already frozen')
    original_path = EXP / 'configs/next/5070/mlm_p1_kl_3ep.yaml'
    original = yaml.safe_load(original_path.read_text())
    if not SAMPLE.exists():
        sources = _resolve_train_data_sources(original, original['sentence_transformers'], config_path=str(original_path))
        if len(sources) != 1:
            raise ValueError('Unexpected original A sources')
        source = sources[0].path
        selected, count = recover_sample(source)
        save_json(SAMPLE, {'texts': selected, 'source': str(source), 'source_sha256': digest(source),
                          'original_config_sha256': digest(original_path), 'unique_documents': count,
                          'method': 'Original document_sample: unique positives then negatives, even_sample 256; SHA256 deduplication',
                          'time': now()})
    controller = deepcopy(original['sentence_transformers']['regularizer_control'])
    controller['warmup_steps'] = 0
    controller['density']['query_ratio'] = 0.05
    path = EXP / 'configs/next/5070/mlm-followup-20261111-s1.yaml'
    config = yaml.safe_load(path.read_text())
    config['sentence_transformers']['regularizer_control'] = controller
    config['sentence_transformers']['splade_activation_stats'].pop('stop_below', None)
    config['hparams'][0]['document_regularizer_weight'] = 0.00192
    config['sentence_transformers']['query_regularizer_weight'] = 0.000096
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    manifest_path = ROOT / 'logs/mlm-followup-20261111-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['specs']['s1']['config_sha256'] = digest(path)
    save_json(manifest_path, manifest)
    save_json(ROOT / 'logs/mlm-d-plan-20261112-controller.json', {
        'time': now(), 'controller': controller, 'sample': str(SAMPLE), 'sample_sha256': digest(SAMPLE),
        's1_config_sha256': digest(path), 'start_weights': [0.00192, 0.000096],
        'authorization': 'Planner plus explicit user clarification: same sample, ratio .05, no new ramp',
        'density_never_stops_training': True})
    print('S1 controller configured; original sample recovered; no GPU work.', flush=True)


if __name__ == '__main__':
    main()
