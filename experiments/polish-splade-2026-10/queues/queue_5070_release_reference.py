"""After S1: diagnostic D, original-model public reference, CPU-only F2 report. No training."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, now, save_json

PREFIX = 'release-reference-20261113'
PLAN = ROOT / f'logs/{PREFIX}-plan.json'
STATE = ROOT / f'logs/{PREFIX}-state.json'
RESULT = EXP / f'results/data/{PREFIX}.json'
PRIORITY = ROOT / 'logs/release-benchmarks-priority-20261114.json'
REPORT = EXP / 'results/summary_5070_release_reference_20261113.md'
QUERY_RESULT = EXP / 'results/data/mlm-query-replan-20261112.json'


def status(value, **extra):
    save_json(STATE, dict(status=value, updated_at=now(), pid=os.getpid(), **extra))


def priority_pending():
    if not PRIORITY.exists():
        return False
    try:
        return not json.loads(PRIORITY.read_text()).get('allow_benchmarks_in_gap', False)
    except (ValueError,OSError):
        return True


def extract_scores(raw, expected):
    scores = {}
    for model in raw.get('results', []):
        for task in expected:
            metrics = model.get(task)
            if metrics is None:
                continue
            value = next((v for k, v in metrics.items() if k.lower() == 'ndcg@10'), None) if isinstance(metrics, dict) else metrics
            if not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'Invalid nDCG@10: {task}')
            scores[task] = value
    if set(scores) != set(expected):
        raise ValueError(f'Missing tasks: {sorted(set(expected)-set(scores))}')
    return scores


def aggregate(scores, expected):
    complete = set(scores) == set(expected)
    return {'tasks': scores, 'n_tasks': len(scores), 'expected_tasks': len(expected), 'complete': complete,
            'mean_ndcg@10': sum(scores.values()) / len(scores) if complete and scores else None,
            'partial_mean_ndcg@10': sum(scores.values()) / len(scores) if scores and not complete else None}


def run(argv, label, env):
    """Monitor progress and yield evaluation jobs for tomorrow's release priority."""
    path = ROOT / f'logs/{PREFIX}-{label}.log'
    with path.open('a') as output:
        child = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        while child.poll() is None:
            if min(__import__('shutil').disk_usage('/mnt/c').free,
                                        __import__('shutil').disk_usage(ROOT / 'cache').free) < 2_000_000_000:
                reason = 'low_disk'
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                status('paused_' + reason, action=label, log=str(path), cache='preserved; no cleanup')
                return False
            status('finishing_task_before_release' if priority_pending() else 'running',
                   action=label, worker_pid=child.pid, log=str(path))
            time.sleep(15)
    if child.returncode:
        raise RuntimeError(f'{label}: exit={child.returncode}; inspect {path}')
    return True


def wait_priority():
    if priority_pending():
        status('paused_release_priority', marker=str(PRIORITY))
        # Exit releases gpu_5070.lock, including when priority arrives between jobs.
        raise SystemExit(0)


def matched_stage2(arm, control, env):
    """Calibrate against T1-A cost without choosing a model by its quality score."""
    target = control['cost']['metrics']['postings_per_query']
    selected = arm['selected']
    if abs(arm['cost']['metrics']['postings_per_query'] / target - 1) <= .05:
        return {'used_existing_selected_form':True, 'cost_ratio':arm['cost']['metrics']['postings_per_query']/target,
                'tiny10':arm['tiny10'], 'heldout8':arm['heldout8'], 'model':selected['model'],
                'note':'Within5% cost tolerance; tolerance is calibration, not a quality/significance threshold'}
    import queue_5070_stage2 as measures
    trained = json.loads((ROOT/'logs/mlm-followup-20261111-s1-stage2-training.json').read_text())
    source = ROOT/trained['final']
    variants = []
    def profile(threshold):
        path = source if threshold == 0 else measures.shifted_export(source,ROOT/'cache'/PREFIX/f's1-costmatch-{threshold:.5f}',threshold)
        label = f's1-costmatch-{threshold:.5f}'
        cost_path = EXP/f'results/sparsity/{PREFIX}-{label}.json'
        wait_priority()
        if not cost_path.exists():
            if not run([str(PYTHON),'scripts/splade_index_cost.py','--model',f'model={path}',
                        '--device','cuda','--max-seq-length','512','--seed','42','--output-json',str(cost_path)],label,env):
                raise SystemExit(0)
        value = json.loads(cost_path.read_text())
        assert value['n_docs'] == value['n_queries'] == 1350
        row = {'threshold':threshold,'model':str(path),'cost_file':str(cost_path),
               'postings':value['models']['model']['postings_per_query']}
        variants.append(row)
        return row
    low, high = 0., 2.
    first = profile(low)
    if first['postings'] >= target:
        for _ in range(9):
            mid = (low+high)/2
            row = profile(mid)
            if abs(row['postings']/target-1) <= .05:
                break
            if row['postings'] > target:
                low = mid
            else:
                high = mid
    best = min(variants,key=lambda row:abs(row['postings']/target-1))
    snapshots = [dict(row) for row in variants]
    best = dict(best)
    best.update(cost_ratio=best['postings']/target,within5percent=abs(best['postings']/target-1)<=.05,
                selection='closest sampled cost; no use of quality for bias selection',variants=snapshots)
    # Independent task-set evaluations, retaining cache and exact benchmark code.
    for taskset, count in [('tiny10',10),('heldout8',8)]:
        directory = ROOT/'cache'/PREFIX/f's1-costmatch-eval-{taskset}'
        directory.mkdir(parents=True,exist_ok=True)
        config = directory/'models.json'
        save_json(config,[{'name':best['model'],'type':'splade','fp16':True,'quantize_queries':True,
                          'max_seq_length':512,'batch_size':16,'threads':6}])
        raw = directory/'results.json'
        if not raw.exists():
            if not run([str(PYTHON),str(ROOT/'scripts/run_pirb.py'),str(ROOT/'third_party/pirb/run_benchmark.py'),
                '--models_config',str(config),'--benchmark_config',str(ROOT/f'configs/pirb_tasks/{taskset}.json'),
                '--data_dir',str(ROOT/'third_party/pirb/data'),'--cache_dir',str(directory/'cache'),
                '--scope','full','--results_json',str(raw)],f's1-costmatch-{taskset}',env):
                raise SystemExit(0)
        models = json.loads(raw.read_text())['results']
        sys.path.insert(0,str(ROOT/'third_party/pirb'))
        from data import Benchmark
        expected = [task.task_id for task in Benchmark.from_config(str(ROOT/f'configs/pirb_tasks/{taskset}.json')).tasks]
        assert len(expected) == count
        scores = extract_scores({'results':models},expected)
        score = sum(scores.values())/count
        best[taskset] = {'score':score,'delta_T1_A':score-control[taskset]['score'],'file':str(raw)}
    return best


def disk_requirement(group, directory):
    # Reserve a conservative expansion of source JSONL; retain all generated artifacts.
    required = 4_000_000_000 + group['passages_bytes'] * 8
    existing = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file() and not p.is_symlink()) if directory.exists() else 0
    return max(4_000_000_000, required - existing)


def report(result, plan):
    native = result.get('polish-splade', {})
    bm25 = result.get('bm25', {})
    lines = ['# Odniesienie do wydania: oryginalny sdadas/polish-splade', '',
        'Stan: ' + result.get('status', 'pending') + '; aktualizacja ' + now() + '.', '',
        'Zestaw: `' + plan['public_config'] + '` (identyczny z `' + plan['canonical_config'] + '`, SHA256 ' + plan['public_config_sha256'] + ').',
        'PIRB quantized, fp16, max_seq_length=512, pełne query/scope=full, nDCG@10 w skali0–100. Średnia to makrośrednia wszystkich32 zadań; nie liczymy wyniku pełnego, jeśli brakuje choć jednego.',
        'Snapshot oryginału: `' + plan['source'] + '`, SHA256 wag ' + plan['source_sha256'] + '. Historyczny base-splade-wrapped nie jest używany.', '',
        '| Zadanie | polish-splade | BM25 |', '|---|---:|---:|']
    for task in plan['task_ids']:
        values = [native.get('tasks', {}).get(task), bm25.get('tasks', {}).get(task)]
        lines.append('| ' + task + ' | ' + ' | '.join(f'{v:.4f}' if v is not None else 'oczekuje' for v in values) + ' |')
    lines += ['', 'polish-splade: ' + str(native.get('n_tasks', 0)) + '/32; pełna średnia=' + str(native.get('mean_ndcg@10')),
              'BM25: ' + str(bm25.get('n_tasks', 0)) + '/32; pełna średnia=' + str(bm25.get('mean_ndcg@10')),
              '', '## Gęstość i koszt', '',
              'Profile kosztu są na stałej próbce1350 dokumentów/1350 zapytań, nie na pełnych korpusach32 zadań. Nie mieszać postings z innym rozmiarem próbki.',
              json.dumps(result.get('profile', {}), ensure_ascii=False, indent=2), '',
              '## Etap2 po S1', '', json.dumps(result.get('S1_stage2', {}), ensure_ascii=False, indent=2), '',
              '## Diagnostyka D i F2', '',
              'D: `results/summary_5070_diagnostic_20261112.md` (z dopisanymi q0, S1-final, S1-stage2).',
              'Projekt F2: `docs/F2-DESIGN-5070-2026-11-13.md`; gotowy jako projekt, bez uruchomienia sond lub treningów.', '',
              '## Dysk i pierwszeństwo wydania', '',
              'Ta kolejka nie usuwa plików ani cache. Jeśli brakuje miejsca, raportuje oczekiwanie i konkretne katalogi ukończonych benchmarków do ręcznego sprawdzenia. Marker `' + str(PRIORITY) + '` pozwala dokończyć bieżące pojedyncze zadanie, zapisuje wynik i oddaje GPU przed następnym. Nie dotyka treningów.', '']
    if result.get('pending_disk'):
        lines += ['Oczekujące grupy: ' + json.dumps(result['pending_disk'], ensure_ascii=False), '',
                  'Zakończone cache tej kolejki, potencjalnie do ręcznego usunięcia po sprawdzeniu (nigdy automatycznie):']
        for path in result.get('completed_cache_dirs', []):
            directory = Path(path)
            size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file() and not p.is_symlink())
            lines.append(f'- {size/2**30:.2f} GiB: `wsl -d Ubuntu -- rm -r -- {path}`')
    REPORT.write_text('\n'.join(lines) + '\n')


def main():
    import fcntl
    import shutil
    os.chdir(ROOT)
    plan = json.loads(PLAN.read_text())
    for path, sha in [(plan['public_config'], plan['public_config_sha256']),
                      (str(Path(plan['source'])/'model.safetensors'), plan['source_sha256'])]:
        if digest(Path(path)) != sha:
            raise ValueError(f'Frozen reference changed: {path}')
    while True:
        wait_priority()
        q = json.loads(QUERY_RESULT.read_text())
        if q.get('status') == 'completed':
            break
        status('waiting_current_queue', dependency=str(QUERY_RESULT), dependency_status=q.get('status'))
        time.sleep(30)
    env = dict(os.environ, WANDB_MODE='disabled', ORPHAN_GUARD_EXEMPT='1',
               PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    javas = list((Path.home()/'opt').glob('jdk-21*')) + list(Path('/usr/lib/jvm').glob('*21*'))
    if javas:
        env['JAVA_HOME'] = str(javas[0]); env['PATH'] = str(javas[0]/'bin')+os.pathsep+env['PATH']
    result = json.loads(RESULT.read_text()) if RESULT.exists() else {'started_at':now(), 'completed_cache_dirs':[]}
    with (ROOT/'logs/gpu_5070.lock').open('a') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except BlockingIOError:
                status('waiting_gpu_lock'); time.sleep(30)
        if not result.get('diagnostic_completed'):
            wait_priority()
            if not run([str(PYTHON), str(Path(__file__).with_name('diagnose_5070_expansion.py')), '--post-s1'], 'D-post-S1', env):
                return
            result['diagnostic_completed'] = now(); save_json(RESULT,result)
        legacy = json.loads((EXP/'results/data/mlm-followup-20261111.json').read_text())
        import queue_5070_query_front as front
        control = front.stage2_arm('t1-a')
        arm = legacy['s1-stage2']
        ratio = arm['cost']['metrics']['postings_per_query']/control['cost']['metrics']['postings_per_query']
        previous_match = result.get('S1_stage2',{}).get('cost_matched')
        result['S1_stage2'] = {'tiny10':arm['tiny10']['score'], 'heldout8':arm['heldout8']['score'],
            'tiny10_delta_T1_A':arm['tiny10']['score']-control['tiny10']['score'],
            'heldout8_delta_T1_A':arm['heldout8']['score']-control['heldout8']['score'],
            'postings':arm['cost']['metrics']['postings_per_query'], 'postings_ratio_T1_A':ratio,
            'comparison_note':'Same stage2 recipe; report cost ratio explicitly, budget compliance alone is not equal cost'}
        result['S1_stage2']['cost_matched'] = previous_match or matched_stage2(arm,control,env)
        matched = result['S1_stage2']['cost_matched']
        held_delta = matched['heldout8']['score'] - control['heldout8']['score']
        result['S1_stage2']['planner_decision'] = {
            'cost_matched_heldout8_delta': held_delta,
            'argument_for_F2_only': held_delta >= .2,
            'no_training_before_release': '2026-11-26',
            'meaning':'Additional argument for F2 if heldout8 gain>=0.2; never authorization to train'}
        save_json(RESULT,result); report(result,plan)
        # The verified native export preserves every original tensor and both bias aliases.
        model = front.native_baseline_export()
        density = EXP/f'results/sparsity/{PREFIX}-density.json'
        cost = EXP/f'results/sparsity/{PREFIX}-cost.json'
        from queue_5070_stage2 import DENSITY_TASKS
        for path, label, argv in [
            (density, 'native-density', ['scripts/compare_splade_sparsity.py','--model',f'model={model}',
                '--tasks',DENSITY_TASKS,'--max-docs-per-task','300','--max-seq-length','512','--device','cuda','--batch-size','4']),
            (cost, 'native-cost', ['scripts/splade_index_cost.py','--model',f'model={model}',
                '--device','cuda','--max-seq-length','512','--per-task','150','--seed','42','--batch-size','4'])]:
            if not path.exists() and not run([str(PYTHON),*argv,'--output-json',str(path)],label,env):
                return
        cv = json.loads(cost.read_text())
        assert cv['n_docs'] == cv['n_queries'] == 1350
        result['profile'] = {'density_2700docs':json.loads(density.read_text())['model']['ALL'],
                             'cost_1350docs_1350queries':cv['models']['model'], 'cost_file':str(cost)}
        cache = ROOT/'cache'/PREFIX
        for label in ('polish-splade','bm25'):
            result.setdefault(label, aggregate({}, plan['task_ids']))
        # Reuse only explicitly labelled BM25 quantized measurements, not wrapped neural baselines.
        for path in (EXP/'results-regimes/quantized/bm25').glob('*.json'):
            value = json.loads(path.read_text())
            if value.get('regime') == 'quantized' and value.get('model') == 'bm25':
                result['bm25']['tasks'].update({k:v for k,v in value.get('tasks',{}).items() if k in plan['task_ids']})
        while True:
            wait_priority()
            pending = []
            for label in ('polish-splade','bm25'):
                if label == 'bm25' and any(p['model']=='polish-splade' for p in pending):
                    continue  # Do not consume the native-reference disk budget on the optional baseline.
                for group in sorted(plan['groups'], key=lambda g:g['passages_bytes']):
                    if all(t in result[label]['tasks'] for t in group['tasks']):
                        continue
                    directory = cache/label/group['name']
                    needed = disk_requirement(group, directory)
                    free = min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT/'cache').free)
                    if free < needed:
                        pending.append({'model':label,'group':group['name'],'required_bytes':needed,'free_bytes':free})
                        continue
                    directory.mkdir(parents=True,exist_ok=True)
                    config = directory/'models.json'
                    save_json(config,[{'name':str(model),'type':'splade','fp16':True,'quantize_queries':True,
                         'max_seq_length':512,'batch_size':8,'threads':6}] if label=='polish-splade' else [{'name':'bm25'}])
                    task_config = directory/'tasks.json'; save_json(task_config,group['definitions'])
                    legacy_raw = directory/'results.json'
                    if legacy_raw.exists():
                        result[label]['tasks'].update(extract_scores(json.loads(legacy_raw.read_text()),group['tasks']))
                    for task in group['tasks']:
                        if task in result[label]['tasks']:
                            continue
                        wait_priority()
                        raw = directory/f'results-{task}.json'
                        if not raw.exists():
                            if label=='polish-splade' and 'reference_started_at' not in result:
                                result['reference_started_at']=now(); save_json(RESULT,result)
                            argv = [str(PYTHON),str(ROOT/'scripts/run_pirb.py'),str(ROOT/'third_party/pirb/run_benchmark.py'),
                                '--models_config',str(config),'--benchmark_config',str(task_config),'--data_dir',str(ROOT/'third_party/pirb/data'),
                                '--cache_dir',str(directory/'cache'),'--scope',task,'--results_json',str(raw)]
                            if not run(argv,label+'-'+task,env):
                                return
                        result[label]['tasks'].update(extract_scores(json.loads(raw.read_text()),[task]))
                        result[label] = aggregate(result[label]['tasks'],plan['task_ids'])
                        if str(directory) not in result['completed_cache_dirs']:
                            result['completed_cache_dirs'].append(str(directory))
                        result.update(status='benchmark_running',pending_disk=pending)
                        save_json(RESULT,result); report(result,plan)
                        wait_priority()  # persist completed task before yielding the shared GPU lock
                    result[label] = aggregate(result[label]['tasks'],plan['task_ids'])
                    save_json(RESULT,result); report(result,plan)
            if not pending:
                break
            result.update(status='waiting_disk',pending_disk=pending)
            save_json(RESULT,result); report(result,plan)
            status('waiting_disk',report=str(REPORT),pending=pending,cleanup='manual commands only; no files removed')
            time.sleep(30)
        for label in ('polish-splade','bm25'):
            result[label] = aggregate(result[label]['tasks'],plan['task_ids'])
            if not result[label]['complete']:
                raise ValueError(f'Incomplete full public benchmark: {label}')
        result.update(status='completed_no_new_training',finished_at=now(),F2_design_ready=True)
        save_json(RESULT,result); report(result,plan)
        status('completed_no_new_training',report=str(REPORT),next='GPU may idle; release package benchmarks take priority')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('failed',error=str(exc))
        raise
