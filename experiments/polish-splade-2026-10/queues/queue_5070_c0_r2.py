"""Authorized C0 after step0; R2 waits for exact candidate assets and model consent."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, now, save_json
import queue_5070_followup as f
from queue_5070_rq import measured

RESULT=EXP/'results/data/reranker-C0-R2-20261114.json'
STATE=ROOT/'logs/reranker-C0-R2-20261114-state.json'

def status(value,**kw):save_json(STATE,dict(status=value,time=now(),pid=os.getpid(),**kw))

def require_space(required,action):
    import shutil
    while min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT/'cache').free)<required:
        status('waiting_disk',action=action,required_free_bytes=required)
        time.sleep(30)

def command(argv,label,env):
    import shutil
    log=ROOT/f'logs/reranker-20261114-{label}.log'
    require_space(4_000_000_000,label)
    with log.open('a') as out:
        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        while child.poll() is None:
            status('running',action=label,worker_pid=child.pid,log=str(log),
                   free_bytes=min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT/'cache').free))
            # No restart loop on low disk: exit the child only at the emergency reserve,
            # then wait for manual space recovery, preserving every artifact.
            if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT/'cache').free)<2_000_000_000:
                import signal
                os.killpg(child.pid,signal.SIGTERM);child.wait()
                raise RuntimeError(f'{label}: emergency disk reserve reached; artifacts preserved, resume after freeing space')
            time.sleep(15)
        if child.returncode:raise RuntimeError(f'{label} failed; see {log}')

def evaluate(model,label,taskset,env):
    from queue_5070_release_reference import extract_scores
    sys.path.insert(0,str(ROOT/'third_party/pirb'))
    from data import Benchmark
    expected=[t.task_id for t in Benchmark.from_config(str(ROOT/f'configs/pirb_tasks/{taskset}.json')).tasks]
    result=EXP/f'results-regimes/quantized/mlm-followup-20261111-{label}/{taskset}.json'
    if result.exists():
        old=json.loads(result.read_text())
        if old.get('n_tasks')==len(expected) and set(old.get('tasks',{}))==set(expected):
            return {'score':old['mean_ndcg@10'],'file':str(result)}
    cache=ROOT/f'cache/reranker-eval-20261114/{label}/{taskset}'
    cache.mkdir(parents=True,exist_ok=True)
    config=cache/'models.json';raw=cache/'results.json'
    save_json(config,[{'name':str(model),'type':'splade','fp16':True,'quantize_queries':True,
                      'max_seq_length':512,'batch_size':16,'threads':6}])
    if not raw.exists():
        command([str(PYTHON),str(ROOT/'scripts/run_pirb.py'),str(ROOT/'third_party/pirb/run_benchmark.py'),
            '--models_config',str(config),'--benchmark_config',str(ROOT/f'configs/pirb_tasks/{taskset}.json'),
            '--data_dir',str(ROOT/'third_party/pirb/data'),'--cache_dir',str(cache/'cache'),
            '--scope','full','--results_json',str(raw)],label+'-'+taskset,env)
    scores=extract_scores(json.loads(raw.read_text()),expected)
    score=sum(scores.values())/len(expected)
    save_json(result,{'regime':'quantized','model':str(model),'tasks':scores,'n_tasks':len(expected),
                     'mean_ndcg@10':score,'max_seq_length':512,'raw_file':str(raw)})
    return {'score':score,'file':str(result)}

def report(result):
    from queue_5070_query_front import stage2_arm
    reference=stage2_arm('t1-b')
    previous=json.loads((EXP/'results/data/rq-results-20261113.json').read_text())['arms']['rr']
    arms=[('T1-B',reference),('R1',previous),('C0',result.get('C0')),('R1-gt',result.get('R1-gt')),('R2',result.get('R2'))]
    lines=['# T1-B / R1 / C0 / R2','', '| Model | tiny10 | heldout8 | postings/query |', '|---|---:|---:|---:|']
    for name,arm in arms:
        lines.append(f"| {name} | {arm['tiny10']['score']:.4f} | {arm['heldout8']['score']:.4f} | {arm['cost']['metrics']['postings_per_query']:.2f} |" if arm else f'| {name} | oczekuje | oczekuje | oczekuje |')
    lines+=['','C0: wyłącznie obecny zespół, minmax per row i identyczna zamrożona temperatura R1. Mediana P(pos) C0 wynosi0.82705; osobno w kroku0 porównano też wariant z ponownym dopasowaniem mediany0.83930. Nie mieszać tych dwóch definicji.',
             '', '## Odczyt', '',json.dumps(result.get('C0_comparison',{}),ensure_ascii=False,indent=2),
             '', 'Brak replikacji po seedach: C0 służy rozdzieleniu normalizacji i rerankerów, lecz zbliżenie wyniku do R1 nie jest samodzielnym dowodem wyłącznej przyczyny.',
             '', '## Per zadanie', '', '| Model | Zbiór | Zadanie | nDCG@10 |', '|---|---|---|---:|']
    for name,arm in arms:
        if arm:
            for taskset in ['tiny10','heldout8']:
                for task,value in json.loads(Path(arm[taskset]['file']).read_text())['tasks'].items():
                    lines.append(f'| {name} | {taskset} | {task} | {value:.4f} |')
    lines+=['','Paczka oryginalnego minera i soup-v9b przyjęta 14.11; oba rerankery pobrane za zgodą użytkownika. Kolejność C0 → R1-gt → odtworzenie top60 i ocen → R2; benchmarki wydania w lukach, termin 20.11. Dalszych treningów poza zatwierdzonym R2 nie uruchamiać.']
    (EXP/'results/summary_5070_C0_R2_20261114.md').write_text('\n'.join(lines)+'\n')

def main():
    global STATE
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['c0','r1gt'],default='c0');args=parser.parse_args()
    action=args.arm;key='C0' if action=='c0' else 'R1-gt';tag='rq-'+action
    STATE=ROOT/f'logs/reranker-{action}-20261114-state.json'
    import fcntl
    import yaml
    os.chdir(ROOT)
    step0=EXP/'results/data/reranker-step0-20261114.json'
    if not step0.exists():raise ValueError('Step0 must be complete before C0')
    env=dict(os.environ,WANDB_MODE='disabled',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',
        TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONPATH=str(ROOT),
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    javas=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
    if javas:env['JAVA_HOME']=str(javas[0]);env['PATH']=str(javas[0]/'bin')+os.pathsep+env['PATH']
    status('preparing_'+key)
    subprocess.run([str(PYTHON),str(f.KITCHEN/'build_rq_rows_5070.py'),str(ROOT),action],cwd=ROOT,env=env,check=True)
    source=EXP/'configs/next/5070/rq-20261113-rr.yaml'
    config=yaml.safe_load(source.read_text());config['runs_dir']='runs/arm-reranker-20261114-'+action
    data=ROOT/f'datasets/arms/reranker-20261114/{key}-scored.jsonl'
    config['train_data']=str(data.relative_to(ROOT))
    target=EXP/f'configs/next/5070/reranker-20261114-{action}.yaml'
    if target.exists() and yaml.safe_load(target.read_text())!=config:raise ValueError('C0 config changed')
    target.write_text(yaml.safe_dump(config,sort_keys=False))
    manifest=json.loads(f.MANIFEST.read_text())
    original=json.loads((ROOT/'logs/mlm-stage2-20261111-manifest.json').read_text())['specs']['t1-b']
    spec={'tag':tag,'config':str(target),'config_sha256':digest(target),'data':str(data),
        'start':original['start'],'start_sha256':original['start_sha256'],
        'run_name':'arm-reranker-20261114-'+action,'epochs':2,'batch_size':2,'accumulation':16,'quarter_measurements':False}
    if tag in manifest['specs'] and manifest['specs'][tag]!=spec:raise ValueError('Inputs changed')
    manifest['specs'][tag]=spec;save_json(f.MANIFEST,manifest)
    if action=='r1gt':
        while not RESULT.exists() or 'C0' not in json.loads(RESULT.read_text()):
            status('waiting_C0');time.sleep(20)
    result=json.loads(RESULT.read_text()) if RESULT.exists() else {'started_at':now(),'step0':str(step0)}
    save_json(RESULT,result);report(result)
    with (ROOT/'logs/reranker-C0-R2.lock').open('a') as own,(ROOT/'logs/gpu_5070.lock').open('a') as gpu:
        fcntl.flock(own,fcntl.LOCK_EX)
        while True:
            try:fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:status('waiting_current_benchmark_task');time.sleep(15)
        if key not in result:
            f.bind_measurements();f.__file__=str(Path(__file__).with_name('queue_5070_s1_worker.py'))
            f.measurements.run_command=command
            f.measurements.evaluate=evaluate
            f.wait_disk=lambda label:require_space(8_000_000_000 if label.endswith('-train') else 4_000_000_000,label)
            status(key+'_training',config=str(target))
            trained=f.train(tag,env)
            status(key+'_evaluation')
            result[key]=measured(Path(trained['final']),tag,env)
            from queue_5070_query_front import stage2_arm
            reference=stage2_arm('t1-b');arm=result[key]
            result[key+'_comparison']={'tiny10_delta':arm['tiny10']['score']-reference['tiny10']['score'],
                'heldout8_delta':arm['heldout8']['score']-reference['heldout8']['score'],
                'postings_ratio':arm['cost']['metrics']['postings_per_query']/reference['cost']['metrics']['postings_per_query']}
            save_json(RESULT,result)
            report(result)
    result.update(status=key+'_completed_R2_waits_for_evening_assets',updated_at=now())
    save_json(RESULT,result);status(result['status'],result=str(RESULT),next='R2 preparation; benchmark gaps only with preserved priority')
    if action=='r1gt' and not (ROOT/'logs/r2-assets-20261114-ready.json').exists():
        marker=ROOT/'logs/release-benchmarks-priority-20261114.json'
        choice=json.loads(marker.read_text())
        if not choice.get('hold_for_release_package'):
            choice.update(allow_benchmarks_in_gap=True,reason='C0 and R1-gt completed; awaiting exact R2 assets')
            save_json(marker,choice)
            subprocess.run(['systemctl','--user','start','splade-release-reference.service'],check=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:status('failed',error=repr(exc));raise
