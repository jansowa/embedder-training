"""Verified release: full32 -> static32 -> remaining reference; pause at task boundaries."""
import json
import os
from pathlib import Path
import sys
import time
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT,EXP,PYTHON,save_json,now,digest
from queue_5070_release_reference import extract_scores,disk_requirement
import queue_5070_c0_r2 as jobs

STATE=ROOT/'logs/release-package-20261114-state.json'
RESULT=EXP/'results/data/release-package-20261114.json'
PRIORITY=ROOT/'logs/release-benchmarks-priority-20261114.json'
STATIC_GATE=ROOT/'logs/release-static-model-gate.json'


def status(value,**extra):save_json(STATE,dict(status=value,time=now(),pid=os.getpid(),**extra))


def available():
    priority=json.loads(PRIORITY.read_text())
    return not priority.get('user_stop') and priority.get('allow_benchmarks_in_gap',False)


def main(static_catchup=False):
    import fcntl,shutil
    os.chdir(ROOT)
    with (ROOT/'logs/release-package-20261114.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assets=json.loads((ROOT/'logs/r2-assets-20261114-ready.json').read_text())
        package=Path(assets['release']);model=package/'full/soup-v20-dqf-bias015'
        static=package/'static/st-soup-v20-dqf-bias015-static-phr2-k8-kd-r2-query'
        plan=json.loads((ROOT/'logs/release-reference-20261113-plan.json').read_text())
        if digest(Path(plan['public_config']))!=plan['public_config_sha256']:raise ValueError('Public32 task set changed')
        result=json.loads(RESULT.read_text()) if RESULT.exists() else dict(started_at=now(),taskset=plan['public_config'],taskset_sha256=plan['public_config_sha256'],deadline='2026-11-20',regime='quantized',models={})
        env=dict(os.environ,WANDB_MODE='disabled',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        javas=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
        if javas:env['JAVA_HOME']=str(javas[0]);env['PATH']=str(javas[0]/'bin')+os.pathsep+env['PATH']
        jobs.STATE=STATE
        for label in (['static'] if static_catchup else ['full','static']):
            if label=='static' and STATIC_GATE.exists() and not json.loads(STATIC_GATE.read_text()).get('ready',False):
                status('waiting_latest_static_model',reason='User reports transferred static model is outdated; latest model not yet available');return
            scores=result['models'].setdefault(label,{'tasks':{}})['tasks']
            result['models'][label].update(document_model=str(model),document_weights_sha256=digest(model/'model.safetensors'),
                query_model=str(static if label=='static' else model))
            for group in sorted(plan['groups'],key=lambda g:g['passages_bytes']):
                directory=ROOT/'cache/release-package-20261114'/group['name']
                for task in group['tasks']:
                    if static_catchup and task not in result['models'].get('full',{}).get('tasks',{}):continue
                    if task in scores:continue
                    while not available():status('waiting_reranker_priority',model=label,task=task);time.sleep(20)
                    required=disk_requirement(group,directory)
                    while min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT/'cache').free)<required:
                        status('waiting_disk_no_deletions',model=label,task=task,required_bytes=required)
                        time.sleep(30)
                        if not available():return
                    with (ROOT/'logs/gpu_5070.lock').open('a') as gpu:
                        fcntl.flock(gpu,fcntl.LOCK_EX)
                        if not available():status('yielded_at_task_boundary');return
                        required=disk_requirement(group,directory)
                        if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(ROOT/'cache').free)<required:
                            status('waiting_disk_no_deletions',model=label,task=task,required_bytes=required)
                            return  # Release the GPU lock if space changed during acquisition.
                        directory.mkdir(parents=True,exist_ok=True)
                        config=directory/(label+'-models.json');tasks=directory/'tasks.json';raw=directory/(label+'-results-'+task+'.json')
                        definition=dict(name=str(model),type='splade',fp16=True,quantize_queries=True,max_seq_length=512,batch_size=8,threads=6)
                        if label=='static':definition['static_query_model']=str(static)
                        save_json(config,[definition])
                        save_json(tasks,group['definitions'])
                        jobenv=dict(env)
                        if label=='static':jobenv['PIRB_STATIC_QUERY_MODEL']=str(static)
                        wrapper='scripts/run_pirb_static_query.py' if label=='static' else 'scripts/run_pirb.py'
                        if not raw.exists():
                            jobs.command([str(PYTHON),str(ROOT/wrapper),str(ROOT/'third_party/pirb/run_benchmark.py'),
                                '--models_config',str(config),'--benchmark_config',str(tasks),'--data_dir',str(ROOT/'third_party/pirb/data'),
                                '--cache_dir',str(directory/'cache'),'--scope',task,'--results_json',str(raw)],'release-'+label+'-'+task,jobenv)
                        scores.update(extract_scores(json.loads(raw.read_text()),[task]))
                        result['models'][label].update(n_tasks=len(scores),mean_ndcg_at10=sum(scores.values())/len(scores),complete=set(scores)==set(plan['task_ids']))
                        result.update(updated_at=now(),status='running');save_json(RESULT,result)
                        status('task_completed',model=label,task=task,completed=len(scores),total=32)
        if static_catchup:
            expected=set(result['models']['full']['tasks'])
            if not expected.issubset(result['models']['static']['tasks']):raise ValueError('Static catchup is incomplete')
            result.update(status='static_catchup_complete',updated_at=now());save_json(RESULT,result)
            status('static_catchup_complete',completed=len(expected));return
        result.update(status='full_and_static_complete',finished_at=now());save_json(RESULT,result);status(result['status'])
        subprocess.run(['systemctl','--user','start','splade-release-reference.service'],check=True)


if __name__=='__main__':
    try:main(static_catchup='--static-catchup' in sys.argv[1:])
    except Exception as exc:status('failed_requires_review',error=repr(exc));raise
