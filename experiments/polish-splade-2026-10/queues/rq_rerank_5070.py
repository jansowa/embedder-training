"""R0: fixed T1-B top50, bounded GPU teacher scoring, per-task PIRB nDCG."""
from __future__ import annotations
import gc
import gzip
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, digest, save_json, now
from rq_policy_5070 import ensemble, r0_decision

CACHE = ROOT / 'cache/rq-20261113'
RESULT = EXP / 'results/data/rq-r0-20261113.json'


def retrieve_candidates(followup, env):
    """Existing regime wrapper deletes its retrieval cache; use PIRB directly and retain it."""
    plan_path = ROOT / 'logs/mlm-rq-20261113-plan.json'
    plan = json.loads(plan_path.read_text())
    control = plan['control']
    variant = next(v for v in control['variants'] if v['threshold'] == control['selected_threshold'])
    source = Path(variant['model'])
    cache = CACHE / 'retrieval'
    cache.mkdir(parents=True, exist_ok=True)
    config = cache / 'models_config.json'
    save_json(config, [{'name':str(source), 'type':'splade', 'fp16':True,
                       'quantize_queries':True, 'max_seq_length':512, 'batch_size':16, 'threads':6}])
    command = [str(ROOT/'.venv/bin/python'), str(ROOT/'scripts/run_pirb.py'),
        str(ROOT/'third_party/pirb/run_benchmark.py'), '--models_config',str(config),
        '--benchmark_config',str(ROOT/'configs/pirb_tasks/tiny10.json'),
        '--data_dir',str(ROOT/'third_party/pirb/data'), '--cache_dir',str(cache),
        '--scope','full','--results_json',str(cache/'results_raw.json')]
    followup.command(command, 'rq-R0-retrieve-top50', env)
    plan['r0_cache'] = str(cache)
    save_json(plan_path, plan)


def tasks():
    sys.path.insert(0, str(ROOT / 'third_party/pirb'))
    from data import Benchmark
    return Benchmark.from_config(str(ROOT / 'configs/pirb_tasks/tiny10.json')).tasks


def prepare_candidates():
    plan = json.loads((ROOT / 'logs/mlm-rq-20261113-plan.json').read_text())
    source = Path(plan['r0_cache'])
    target = CACHE / 'candidates'
    target.mkdir(parents=True, exist_ok=True)
    metadata = []
    for task in tasks():
        output = target / (task.task_id + '.json.gz')
        marker = output.with_suffix('.manifest.json')
        if marker.exists():
            record = json.loads(marker.read_text())
            if record['sha256'] != digest(output):
                raise ValueError('R0 candidates changed')
            metadata.append(record)
            continue
        files = list((source / task.task_cache_name() / 'results').glob(task.task_id + '_k100_*.jsonl.gz'))
        if len(files) != 1:
            raise FileNotFoundError('Need unambiguous original T1-B top100 cache for ' + task.task_id)
        with gzip.open(files[0], 'rt') as handle:
            hits = {str(row['id']): row for row in map(json.loads, handle)}
        passages = {str(row.id): row for row in task.passages(str(ROOT/'third_party/pirb/data'), verbose=False)}
        queries = []
        selected_docs = {}
        for query in task.queries(str(ROOT/'third_party/pirb/data')):
            retrieved = hits.get(str(query.id), {'hits': [], 'hits_scores': []})
            seen, chosen, scores = set(), [], []
            for passage_id, score in zip(retrieved['hits'], retrieved['hits_scores']):
                passage = passages[str(passage_id)]
                docid = str(passage.parent_id or passage.id)
                if docid in seen or (task.skip_self and docid == str(query.id)):
                    continue
                seen.add(docid)
                chosen.append(docid); scores.append(float(score))
                selected_docs.setdefault(docid, passage.text)
                if len(chosen) == 50:
                    break
            queries.append({'id': str(query.id), 'query': query.text, 'relevant': list(map(str, query.relevant)),
                'relevant_scores': query.relevant_scores, 'ids': chosen, 'base_scores': scores})
        payload = {'task': task.task_id, 'queries': queries, 'documents': selected_docs}
        temporary = output.with_name(output.name+'.partial')
        with gzip.open(temporary, 'wt', encoding='utf-8', compresslevel=1) as handle:
            json.dump(payload, handle, ensure_ascii=False)
        temporary.replace(output)
        record = {'task': task.task_id, 'file': str(output), 'sha256': digest(output),
                  'retrieval_cache': str(files[0]), 'retrieval_sha256': digest(files[0]),
                  'n_queries': len(queries), 'n_pairs': sum(len(q['ids']) for q in queries)}
        save_json(marker, record)
        metadata.append(record)
    save_json(CACHE / 'candidates.json', {'tasks': metadata, 'source_control': 'T1-B bias .15 quantized top100, first50 after skip-self and chunk mapping'})
    print(json.dumps({'tasks': len(metadata), 'pairs': sum(r['n_pairs'] for r in metadata)}, indent=2), flush=True)
    return metadata


class PairScorer:
    def __init__(self, identifier, kind, revision=None):
        import torch
        self.kind, self.identifier = kind, identifier
        if kind == 'cross_encoder':
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.tokenizer = AutoTokenizer.from_pretrained(identifier, revision=revision)
            self.model = AutoModelForSequenceClassification.from_pretrained(identifier, revision=revision,
                device_map='cpu', torch_dtype=torch.float16).to('cuda').eval()
            self.batch = 32
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(identifier, device='cuda', model_kwargs={'torch_dtype': torch.bfloat16})
            self.model.max_seq_length = 512
            self.batch = 32

    def score(self, queries, passages):
        import numpy as np
        import torch
        if self.kind == 'dense':
            # Actual frozen P0 prefix; cosine scaling cancels in per-query min-max.
            uq, up = list(dict.fromkeys(queries)), list(dict.fromkeys(passages))
            q = self.model.encode(['[query]: '+text for text in uq], batch_size=self.batch,
                normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
            d = self.model.encode(up, batch_size=self.batch, normalize_embeddings=True,
                convert_to_tensor=True, show_progress_bar=False)
            qi, di = {v: i for i,v in enumerate(uq)}, {v: i for i,v in enumerate(up)}
            return torch.stack([(q[qi[a]].float()*d[di[b]].float()).sum() for a,b in zip(queries, passages)]).cpu().tolist()
        result, offset = [], 0
        while offset < len(queries):
            stop = min(offset+self.batch, len(queries))
            try:
                with torch.inference_mode():
                    features = self.tokenizer(queries[offset:stop], passages[offset:stop], padding=True,
                        truncation=True, max_length=512, return_tensors='pt').to('cuda')
                    scores = self.model(**features).logits.float().reshape(-1)
                    if len(scores) != stop-offset or not torch.isfinite(scores).all():
                        raise ValueError('Incorrect/nonfinite reranker outputs')
                    result.extend(scores.cpu().tolist())
                offset = stop
            except torch.OutOfMemoryError:
                if self.batch <= 1:
                    raise
                self.batch //= 2
                gc.collect(); torch.cuda.empty_cache()
        return result

    def prepare_dense(self, pack):
        if self.kind != 'dense':
            return
        self.query_texts = list(dict.fromkeys(q['query'] for q in pack['queries']))
        self.doc_texts = list(dict.fromkeys(pack['documents'].values()))
        self.query_positions = {v:i for i,v in enumerate(self.query_texts)}
        self.doc_positions = {v:i for i,v in enumerate(self.doc_texts)}
        self.query_vectors = self.model.encode(['[query]: '+text for text in self.query_texts],
            batch_size=self.batch, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False).float().cpu()
        self.doc_vectors = self.model.encode(self.doc_texts, batch_size=self.batch,
            normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False).float().cpu()

    def dense_cached_score(self, queries, passages):
        import torch
        q = self.query_vectors[[self.query_positions[v] for v in queries]]
        d = self.doc_vectors[[self.doc_positions[v] for v in passages]]
        return (q*d).sum(dim=1).tolist()

    def close(self):
        import torch
        del self.model
        gc.collect(); torch.cuda.empty_cache()


def metric(query, scores):
    from sklearn.metrics import ndcg_score
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:10]
    ids = [query['ids'][i] for i in order]
    values = [scores[i] for i in order]
    relevant = query['relevant']
    negatives = [docid for docid in ids if docid not in set(relevant)]
    all_docs = relevant + negatives
    truth = [float(v) for v in query['relevant_scores']] + [0.]*len(negatives)
    low = min(values) if values else 0.
    predicted = dict(zip(ids, [v-low+1e-6 for v in values]))
    pred = [predicted.get(docid, 0.) for docid in all_docs]
    truth += [0.] * max(0, 10-len(truth)); pred += [0.] * max(0, 10-len(pred))
    return float(ndcg_score([truth], [pred], k=10)*100)


def run():
    import numpy as np
    import torch
    metadata = prepare_candidates()
    plan = json.loads((ROOT/'logs/mlm-rq-20261113-plan.json').read_text())
    baseline_tasks = {}
    for task in metadata:
        with gzip.open(task['file'], 'rt') as handle:
            pack = json.load(handle)
        baseline_tasks[task['task']] = float(np.mean([metric(query,query['base_scores']) for query in pack['queries']]))
    baseline_mean=float(np.mean(list(baseline_tasks.values())))
    if abs(baseline_mean-plan['control']['tiny10']['score'])>1e-4:
        raise ValueError('R0 retrieval must reproduce T1-B before any teacher evaluation')
    save_json(CACHE/'control-verified.json',{'time':now(),'mean':baseline_mean,'tasks':baseline_tasks})
    definitions = [{'id': 'OPI-PIB/PolDense-400M', 'kind': 'dense', 'label': 'poldense'}] + [
        dict(model, label='rr'+str(i)) for i, model in enumerate(plan['teachers'])]
    timings = {}
    for definition in definitions:
        scorer = None
        start = time.monotonic()
        timing_path=CACHE/'scores'/f"{definition['label']}-timing.json"
        previous_timing=json.loads(timing_path.read_text()) if timing_path.exists() else {'GPU_job_wall_seconds':0.}
        for task in metadata:
            output = CACHE / 'scores' / f"{definition['label']}-{task['task']}.json.gz"
            if output.exists():
                continue
            if scorer is None:
                scorer = PairScorer(definition['id'], definition['kind'], definition.get('revision'))
            with gzip.open(task['file'], 'rt') as handle:
                pack = json.load(handle)
            scorer.prepare_dense(pack)
            result = []
            for offset in range(0, len(pack['queries']), 8):
                part = pack['queries'][offset:offset+8]
                qs = [q['query'] for q in part for _ in q['ids']]
                ds = [pack['documents'][docid] for q in part for docid in q['ids']]
                flat = (scorer.dense_cached_score(qs,ds) if definition['kind']=='dense' else scorer.score(qs,ds)) if qs else []
                position = 0
                for query in part:
                    n = len(query['ids'])
                    result.append(flat[position:position+n]); position += n
                if offset % 400 == 0:
                    print(f"R0 {definition['id']} {task['task']}: {offset}/{len(pack['queries'])}", flush=True)
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name+'.partial')
            with gzip.open(temporary, 'wt') as handle:
                json.dump({'candidate_sha256': task['sha256'], 'model': definition, 'scores': result}, handle)
            temporary.replace(output)
        if scorer:
            torch.cuda.synchronize(); scorer.close()
            previous_timing={'model':definition['id'],'GPU_job_wall_seconds':previous_timing['GPU_job_wall_seconds']+time.monotonic()-start}
            save_json(timing_path,previous_timing)
        timings[definition['label']] = previous_timing
    scores = {name: {} for name in ('T1-B', 'poldense', 'rr0', 'rr1', 'current_proxy', 'rerankers', 'all')}
    for task in metadata:
        with gzip.open(task['file'], 'rt') as handle:
            pack = json.load(handle)
        components = {}
        for label in ('poldense','rr0','rr1'):
            with gzip.open(CACHE/'scores'/f"{label}-{task['task']}.json.gz", 'rt') as handle:
                component = json.load(handle)
            if component['candidate_sha256'] != task['sha256']:
                raise ValueError('Score alignment changed')
            components[label] = component['scores']
        totals = {name: [] for name in scores}
        for i, query in enumerate(pack['queries']):
            base, dense = query['base_scores'], components['poldense'][i]
            r0, r1 = components['rr0'][i], components['rr1'][i]
            vectors = {'T1-B':base, 'poldense':dense, 'rr0':r0, 'rr1':r1,
                'current_proxy': ensemble([base,dense]) if base else [],
                'rerankers':ensemble([r0,r1]) if base else [],
                'all':ensemble([base,dense,r0,r1]) if base else []}
            for name, values in vectors.items():
                totals[name].append(metric(query, values))
        for name in scores:
            scores[name][task['task']] = float(np.mean(totals[name]))
    means = {name: float(np.mean(list(per_task.values()))) for name,per_task in scores.items()}
    if abs(means['T1-B']-plan['control']['tiny10']['score']) > 1e-4:
        raise ValueError('Cached candidate control does not reproduce original T1-B')
    result = {'completed_at': now(), 'per_task': scores, 'means': means, 'decision': r0_decision(means),
              'teachers': definitions, 'GPU_jobs':timings, 'max_seq_length':512,
              'candidates':str(CACHE/'candidates.json'), 'normalization':'minmax per query before equal-weight mean',
              'warning':'tiny10 used for teacher selection; heldout8 primary for later student interpretation'}
    save_json(RESULT, result)
    lines = ['# R0: nauczyciele na tych samych top50 T1-B', '',
             '| Model/zespół | tiny10 nDCG@10 |', '|---|---:|']
    display={'T1-B':'T1-B','poldense':'PolDense-400M','rr0':plan['teachers'][0]['id'],
             'rr1':plan['teachers'][1]['id'],'current_proxy':'T1-B + PolDense','rerankers':'same rerankery','all':'wszystkie modele'}
    lines += [f'| {display[name]} | {value:.4f} |' for name,value in means.items()]
    lines += ['', '## Per zadanie', '', '| Zadanie | T1-B | PolDense | RR-v3 | BGE-v2-m3 | Obecny proxy | Rerankery | Wszystkie |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for task in scores['T1-B']:
        lines.append('| '+task+' | '+' | '.join(f'{scores[name][task]:.4f}' for name in means)+' |')
    lines += ['', '## Prace GPU', '', '| Model | Czas prac GPU, min |', '|---|---:|']
    for definition in definitions:
        lines.append(f"| {definition['id']} | {timings[definition['label']]['GPU_job_wall_seconds']/60:.2f} |")
    lines += ['', 'Decyzja: '+json.dumps(result['decision'], ensure_ascii=False), '',
              'Per zadanie i czasy prac GPU: `results/data/rq-r0-20261113.json`. Wszystkie modele512tokenów. Zespół obecny to przybliżenie T1-B+PolDense, nie soup-v9b.']
    (EXP/'results/summary_5070_R0_20261113.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    if '--prepare-only' in sys.argv:
        prepare_candidates()
    else:
        run()
