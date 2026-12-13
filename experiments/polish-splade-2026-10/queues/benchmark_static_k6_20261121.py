"""Pause at a saved dose3 checkpoint, benchmark static K6, then resume the queue."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import time

from queue_5070_p1_train import ROOT, EXP, PYTHON, now, save_json
from queue_5070_release_reference import extract_scores

SERVICE='splade-long-124m-20261119.service'
PACKAGE=Path('/mnt/d/work/enkoder-statyczny-v2/transfer-5070-20261121-static-k6')
TABLE=PACKAGE/'static/wide-q600k-phr2-k8-kd-r2-mw020-mask-both-k6'
MODEL=ROOT/'datasets/transfer/unpacked-5070-20261114/release-20261113/full/soup-v20-dqf-bias015'
MODEL_SHA='f54097ea44e47c0d56e060b9b48fa96f789b419a5012996d7602c22ae5ee3e4e'
TABLE_SHA='1c78988160110973f9c786593bf8f9f7a30ee5d725fb12b665c8a0fb85ebd63f'
BASE=ROOT/'cache/regimes/static-k6-20261121'
STATE=ROOT/'logs/benchmark-static-k6-20261121-state.json'
RESULT=EXP/'results/data/benchmark-static-k6-20261121-from3000.json'
QUEUE_STATE=ROOT/'logs/long-msmarco-124m-20261119-state.json'
CHECKPOINT=ROOT/'cache/long-msmarco-124m-20261119/dose3/train/checkpoint-3000'
REPORT=ROOT/'results/benchmark_static_k6.md'
LOG_PREFIX='static-k6-20261121'
SPECIAL={
 'poleval-2022-dev-0-wiki-trivia':(36.21,43.73),
 'poleval-2022-test-A-wiki-trivia':(35.02,41.81),
 'poleval-2022-test-B-wiki-trivia':(34.80,42.93),
 'hotpotqa-pl':(62.34,64.79),'msmarco-pl':(27.35,32.07),
 'nq-pl':(38.26,43.17),'dbpedia-pl':(31.91,34.62)}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def status(name,**kw):
    row=dict(status=name,time=now(),pid=os.getpid(),**kw)
    save_json(STATE,row);print(json.dumps(row),flush=True)

def systemctl(*args):subprocess.run(['systemctl','--user',*args],check=True)

def disk():
    return dict(c_free_bytes=shutil.disk_usage('/mnt/c').free,
                cache_free_bytes=shutil.disk_usage(BASE).free)

def cleanup(directory):
    cache=directory/'cache'
    resolved=cache.resolve()
    assert resolved.is_relative_to(BASE.resolve()) and resolved!=BASE.resolve()
    assert cache.name=='cache' and not cache.is_symlink()
    if cache.exists():shutil.rmtree(cache)

def pause():
    deadline=time.monotonic()+3*3600
    expected_step=int(CHECKPOINT.name.split('-')[-1])
    required=['model.safetensors','optimizer.pt','scheduler.pt','trainer_state.json','rng_state.pth']
    status('waiting_checkpoint',checkpoint=str(CHECKPOINT),expected_step=expected_step)
    while True:
        try:q=json.loads(QUEUE_STATE.read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(.02);continue
        if q.get('status')!='running' or q.get('action')!='124m-train-dose3':
            raise RuntimeError('Training is no longer the expected active worker; no signal sent')
        try:
            saved=json.loads((CHECKPOINT/'trainer_state.json').read_text())
            complete=saved['global_step']==expected_step and all((CHECKPOINT/n).stat().st_size>0 for n in required)
            if complete:
                # trainer_state.json is saved after weights, optimizer, scheduler
                # and RNG. Stop the worker in the save phase, before another step.
                os.kill(q['worker_pid'],signal.SIGSTOP)
                os.kill(q['pid'],signal.SIGSTOP)
                try:
                    with (CHECKPOINT/'model.safetensors').open('rb') as stream:
                        size=struct.unpack('<Q',stream.read(8))[0]
                        json.loads(stream.read(size))
                    systemctl('disable',SERVICE)
                    systemctl('stop',SERVICE)
                except BaseException:
                    for pid in (q['pid'],q['worker_pid']):
                        try:os.kill(pid,signal.SIGCONT)
                        except ProcessLookupError:pass
                    raise
                return saved
        except (FileNotFoundError,json.JSONDecodeError):pass
        if time.monotonic()>deadline:raise RuntimeError('Checkpoint did not arrive; training left untouched')
        time.sleep(.02)

def benchmark(task,group,env,result,reuse=False):
    directory=BASE/group['name'];directory.mkdir(parents=True,exist_ok=True)
    raw=directory/(task+'.json')
    if raw.exists():return extract_scores(json.loads(raw.read_text()),[task])[task]
    current=disk()
    if current['c_free_bytes']<12_000_000_000 or current['cache_free_bytes']<60_000_000_000:
        result['skipped'][task]='Insufficient disk reserve';save_json(RESULT,result)
        status('skipped_disk',task=task,**current);return None
    config=directory/'models.json';tasks=directory/'tasks.json'
    save_json(config,[dict(name=str(MODEL),type='splade',fp16=True,quantize_queries=True,
        max_seq_length=512,batch_size=8,threads=6,static_query_model=str(TABLE))])
    save_json(tasks,group['definitions'])
    jobenv=dict(env)
    if reuse:jobenv['PIRB_REQUIRE_EXISTING_INDEX']='1'
    argv=[str(PYTHON),str(ROOT/'scripts/run_pirb_static_query.py'),str(ROOT/'third_party/pirb/run_benchmark.py'),
          '--models_config',str(config),'--benchmark_config',str(tasks),'--data_dir',str(ROOT/'third_party/pirb/data'),
          '--cache_dir',str(directory/'cache'),'--scope',task,'--results_json',str(raw)]
    log=ROOT/f'logs/{LOG_PREFIX}-{task}.log'
    with log.open('a') as output:
        child=subprocess.Popen(argv,cwd=ROOT,env=jobenv,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while child.poll() is None:
                current=disk();status('benchmarking',task=task,worker_pid=child.pid,log=str(log),**current)
                if min(current.values())<12_000_000_000:raise RuntimeError('Disk reserve reached')
                time.sleep(2)
            if child.returncode:raise RuntimeError('Benchmark failed: '+task)
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    return extract_scores(json.loads(raw.read_text()),[task])[task]

def report(result):
    rows={}
    for line in (PACKAGE/'summary_tb.md').read_text().splitlines():
        cells=[v.strip() for v in line.strip('|').split('|')]
        if len(cells)==11:
            try:rows[cells[1]]=(float(cells[6]),float(cells[2]),float(cells[-1]),'3060')
            except ValueError:pass
    for task,(old,full) in SPECIAL.items():rows[task]=(result['scores'].get(task),old,full,'5070')
    assert len(rows)==32
    lines=['# Benchmark static K6', '', 'Aktualizacja: '+now(), '',
           'Dokumenty: soup-v20-dqf-bias015 (82M), zgodność wydania potwierdzona przez użytkownika.',
           'Tablica: `'+str(TABLE)+'`.', '', '| Zadanie | Nowa tablica | Źródło nowej | Stara C | Pełny 82M |',
           '|---|---:|---|---:|---:|']
    for task,(new,old,full,source) in rows.items():
        value=f'{new:.4f}' if new is not None else 'brak'
        lines.append(f'| {task} | {value} | {source} | {old:.2f} | {full:.2f} |')
    if all(v[0] is not None for v in rows.values()):
        result['mean32']=sum(v[0] for v in rows.values())/32
        lines+=['',f"Średnia 32: nowa **{result['mean32']:.4f}**, stara C **49,98**, pełny 82M **55,01**."]
    else:lines+=['','Średnia 32 niedostępna: pominięte lub nieukończone zadania.']
    lines+=['','Koszt z 3060 (bez ponownego pomiaru): nowa 71,0 wym./zapytanie i 9046 postings/zapytanie; stara 75,9 i 9651.',
            '',f'SHA256 tablicy: `{TABLE_SHA}`.',f'SHA256 modelu 82M: `{MODEL_SHA}`.',
            '', 'Kontrola zgodności (tolerancja 0,3 pkt):']
    for task,target in [('maupqa-mqa',18.76),('poleval-2022-test-B-legal-questions',81.19)]:
        value=result['scores'].get(task)
        lines.append(f'- {task}: {value}; oczekiwano {target}; różnica {value-target if value is not None else None}.')
    lines+=['','Dane wykonania:', '```json',json.dumps(result,indent=2,ensure_ascii=False),'```','']
    REPORT.write_text('\n'.join(lines),encoding='utf-8');save_json(RESULT,result)
    subprocess.run(['git','add','--',str(REPORT.relative_to(ROOT))],cwd=ROOT,check=True)
    if subprocess.run(['git','diff','--cached','--quiet','--',str(REPORT.relative_to(ROOT))],cwd=ROOT).returncode:
        subprocess.run(['git','commit','-m','Record static K6 benchmark results','--',str(REPORT.relative_to(ROOT))],cwd=ROOT,check=True)

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/benchmark-static-k6-20261121.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=PACKAGE,check=True)
        assert sha(TABLE/'static_query.safetensors')==TABLE_SHA and sha(MODEL/'model.safetensors')==MODEL_SHA
        result=json.loads(RESULT.read_text()) if RESULT.exists() else dict(started=now(),scores={},skipped={},errors={},model_sha256=MODEL_SHA,table_sha256=TABLE_SHA)
        if result.get('finished'):
            status('complete',result=str(RESULT));return
        if result.get('checkpoint'):
            active=subprocess.run(['systemctl','--user','is-active','--quiet',SERVICE]).returncode==0
            if active:raise RuntimeError('Training already active; refusing to run benchmark concurrently')
            checkpoint=json.loads((CHECKPOINT/'trainer_state.json').read_text())
        else:checkpoint=pause()
        paused=True
        try:
            result.update(checkpoint=str(CHECKPOINT),step=checkpoint['global_step'])
            result.setdefault('before',disk())
            result['checkpoint_lr']=checkpoint['log_history'][-1].get('learning_rate')
            result['resume_command']='systemctl --user start '+SERVICE
            save_json(RESULT,result)
            status('paused',**result)
            subprocess.run([shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'],check=True)
            env=dict(os.environ,PIRB_STATIC_QUERY_MODEL=str(TABLE),PIRB_STORE_DOCVECTORS='0',
                     PIRB_STATIC_QUERY_LOADER='/mnt/d/work/enkoder-statyczny/st-soup-v20-dqf-bias015-static-phr2-k8-kd-r2-mw020/static_query_expansion.py',
                     WANDB_MODE='disabled',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',
                     TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
            java=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
            if java:env.update(JAVA_HOME=str(java[0]),PATH=str(java[0]/'bin')+os.pathsep+env['PATH'])
            plan=json.loads((ROOT/'logs/release-reference-20261113-plan.json').read_text())['groups']
            controls=['maupqa-mqa','poleval-2022-test-B-legal-questions']
            groups=sorted([g for g in plan if set(g['tasks'])&set(SPECIAL)],key=lambda g:g['passages_bytes'])
            work=[(next(g for g in plan if t in g['tasks']),[t]) for t in controls]
            work += [(g,[t for t in g['tasks'] if t in SPECIAL]) for g in groups]
            with (ROOT/'logs/gpu_5070.lock').open('a') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX)
                for group,tasks in work:
                    directory=BASE/group['name']
                    try:
                        for i,task in enumerate(tasks):
                            try:
                                value=benchmark(task,group,env,result,reuse=i>0)
                                if value is not None:result['scores'][task]=value
                                if task in controls and value is not None:
                                    target=dict(zip(controls,[18.76,81.19]))[task]
                                    status('control',task=task,score=value,target=target,delta=value-target,within_tolerance=abs(value-target)<=.3)
                            except Exception as error:
                                result['errors'][task]=repr(error);cleanup(directory)
                            save_json(RESULT,result);report(result)
                    finally:cleanup(directory)
            result['after_cleanup']=disk();save_json(RESULT,result);report(result)
        finally:
            if paused:
                systemctl('enable','--now',SERVICE)
                status('training_resuming',checkpoint=str(CHECKPOINT))
        deadline=time.monotonic()+1200
        log=ROOT/'logs/release-paired-124m-train-dose3.log'
        while time.monotonic()<deadline:
            text=log.read_text(errors='replace')
            marker=text.rfind(f"[INFO] Resumed step {result['step']}/3872")
            if marker>=0 and "'learning_rate':" in text[marker:]:
                result['resume_log_excerpt']=text[marker:][-6000:]
                result['finished']=now();save_json(RESULT,result);report(result)
                status('complete',result=str(RESULT),report=str(REPORT));return
            q=json.loads(QUEUE_STATE.read_text())
            if q.get('status')=='failed_requires_review':raise RuntimeError('Training resume failed; see queue log')
            time.sleep(5)
        raise RuntimeError('Training started but resume telemetry not yet confirmed')

if __name__=='__main__':
    try:main()
    except Exception as error:status('requires_review',error=repr(error));raise
