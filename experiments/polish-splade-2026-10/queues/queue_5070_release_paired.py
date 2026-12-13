"""User-approved per-corpus full/static evaluation and verified cache cleanup."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from queue_5070_p1_train import ROOT, EXP, PYTHON, digest, now, save_json
from queue_5070_release_reference import extract_scores, disk_requirement

STATE=ROOT/'logs/release-package-20261114-state.json'
RESULT=EXP/'results/data/release-package-20261114.json'
STATIC=Path('/mnt/d/work/enkoder-statyczny/st-soup-v20-dqf-bias015-static-phr2-k8-kd-r2-mw020')
CACHE=ROOT/'cache/release-package-20261114'
AUDIT=EXP/'results/data/release-paired-cleanup-20261117.json'


def status(state,**kw):
    save_json(STATE,dict(status=state,time=now(),pid=os.getpid(),**kw))


def free():
    return min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(CACHE).free)


def run(argv,label,env,reuse=False):
    floor=500_000_000 if reuse else 2_000_000_000
    required=1_000_000_000 if reuse else 4_000_000_000
    if free()<required:raise RuntimeError('Insufficient disk reserve before '+label)
    log=ROOT/f'logs/release-paired-{label}.log'
    with log.open('a') as out:
        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while child.poll() is None:
                status('running',action=label,worker_pid=child.pid,log=str(log),free_bytes=free(),existing_index_only=reuse)
                if free()<floor:raise RuntimeError('Disk reserve reached; preserve artifacts and wait for review')
                time.sleep(5)
        except BaseException:
            if child.poll() is None:os.killpg(child.pid,signal.SIGTERM);child.wait()
            raise
        if child.returncode:raise RuntimeError('Failed '+label+'; see '+str(log))


def validated_cleanup(group,result,model_hash,static_hash):
    for label in ('full','static'):
        scores=result['models'][label]['tasks']
        assert all(task in scores and math.isfinite(scores[task]) for task in group['tasks'])
        for task in group['tasks']:
            raw=CACHE/group['name']/((label+'-mw020-' if label=='static' else 'full-results-')+task+'.json')
            measured=extract_scores(json.loads(raw.read_text()),[task])[task]
            assert abs(measured-scores[task])<1e-9, 'Raw and aggregate scores differ'
    assert digest(MODEL/'model.safetensors')==model_hash
    assert digest(STATIC/'query_0_SparseStaticExpansion/static_query.safetensors')==static_hash
    cache=(CACHE/group['name']/'cache').resolve()
    allowed=Path('/home/jsowa/work/embedder-training-5070/cache/release-package-20261114')/group['name']/'cache'
    assert cache==allowed and not cache.is_symlink() and cache.parent.parent==allowed.parent.parent
    if not cache.exists():return
    # Configuration and raw results live beside cache/ and are retained.
    protected={str(p):digest(p) for p in cache.parent.iterdir() if p.is_file()}
    assert protected, 'Expected retained configurations and raw results'
    size=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file() and not p.is_symlink())
    records=json.loads(AUDIT.read_text()) if AUDIT.exists() else []
    row=dict(group=group['name'],path=str(cache),bytes=size,protected_sha256=protected,deleted=False,
             authorized_by='User approved paired full/static then cleanup per corpus, 2026-11-17')
    records.append(row);save_json(AUDIT,records)
    shutil.rmtree(cache)
    assert all(digest(Path(p))==value for p,value in protected.items())
    row.update(deleted=True,verified=True,time=now());save_json(AUDIT,records)


MODEL=ROOT/'datasets/transfer/unpacked-5070-20261114/release-20261113/full/soup-v20-dqf-bias015'


def main():
    os.chdir(ROOT)
    with (ROOT/'logs/release-package-20261114.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=json.loads((ROOT/'logs/release-reference-20261113-plan.json').read_text())
        assert digest(Path(plan['public_config']))==plan['public_config_sha256']
        compatibility=json.loads((EXP/'results/data/static-document-compatibility-20261117.json').read_text())
        assert compatibility['effective_values_match_except_duplicate_alias']
        result=json.loads(RESULT.read_text())
        model_hash=digest(MODEL/'model.safetensors')
        static_hash=digest(STATIC/'query_0_SparseStaticExpansion/static_query.safetensors')
        old=result['models'].get('static',{})
        if old.get('query_model')!=str(STATIC):
            assert not old.get('tasks'), 'Archive old static scores before switching model'
            result['models']['static']=dict(tasks={})
        for label in ('full','static'):
            result['models'][label].update(document_model=str(MODEL),document_weights_sha256=model_hash,
                query_model=str(STATIC if label=='static' else MODEL))
        result['models']['static']['query_weights_sha256']=static_hash
        env=dict(os.environ,WANDB_MODE='disabled',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',
                 TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        java=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
        if java:env['JAVA_HOME']=str(java[0]);env['PATH']=str(java[0]/'bin')+os.pathsep+env['PATH']
        groups=sorted(plan['groups'],key=lambda g:(g['name']!='nq-pl',not all(t in result['models']['full']['tasks'] for t in g['tasks']),g['passages_bytes']))
        for group in groups:
            directory=CACHE/group['name'];directory.mkdir(parents=True,exist_ok=True)
            for label in ('full','static'):
                scores=result['models'][label]['tasks']
                for task in group['tasks']:
                    if task in scores:continue
                    while json.loads((ROOT/'logs/release-benchmarks-priority-20261114.json').read_text()).get('user_stop',True):
                        status('waiting_user_priority',model=label,task=task);time.sleep(10)
                    reuse=label=='static'
                    if not reuse:
                        validation=EXP/'results/data/lucene-no-docvectors-validation-20261117.json'
                        assert validation.exists() and json.loads(validation.read_text())['rankings_identical'], 'Validate compact index format first'
                        existing=sum(p.stat().st_size for p in directory.rglob('*') if p.is_file() and not p.is_symlink())
                        required=max(4_000_000_000,4_000_000_000+20*group['passages_bytes']-existing)
                        if free()<required:status('waiting_disk_compaction',group=group['name'],required_bytes=required);return
                    definition=dict(name=str(MODEL),type='splade',fp16=True,quantize_queries=True,max_seq_length=512,batch_size=8,threads=6)
                    if reuse:definition['static_query_model']=str(STATIC)
                    config=directory/(label+'-paired-models.json');tasks=directory/'tasks.json'
                    raw=directory/((label+'-mw020-' if reuse else 'full-results-')+task+'.json')
                    save_json(config,[definition]);save_json(tasks,group['definitions'])
                    jobenv=dict(env)
                    if reuse:jobenv.update(PIRB_STATIC_QUERY_MODEL=str(STATIC),PIRB_REQUIRE_EXISTING_INDEX='1')
                    else:jobenv['PIRB_STORE_DOCVECTORS']='0'
                    wrapper='scripts/run_pirb_static_query.py' if reuse else 'scripts/run_pirb.py'
                    if not raw.exists():
                        with (ROOT/'logs/gpu_5070.lock').open('a') as gpu:
                            fcntl.flock(gpu,fcntl.LOCK_EX)
                            run([str(PYTHON),str(ROOT/wrapper),str(ROOT/'third_party/pirb/run_benchmark.py'),
                                 '--models_config',str(config),'--benchmark_config',str(tasks),
                                 '--data_dir',str(ROOT/'third_party/pirb/data'),'--cache_dir',str(directory/'cache'),
                                 '--scope',task,'--results_json',str(raw)],label+'-'+task,jobenv,reuse)
                    scores.update(extract_scores(json.loads(raw.read_text()),[task]))
                    result['models'][label].update(n_tasks=len(scores),mean_ndcg_at10=sum(scores.values())/len(scores),complete=set(scores)==set(plan['task_ids']))
                    result.update(status='paired_running',updated_at=now());save_json(RESULT,result)
            validated_cleanup(group,result,model_hash,static_hash)
            if free()<8_000_000_000:status('waiting_disk_compaction',group=group['name'],paired_results_saved=True);return
        status('full_and_static_complete');result['status']='full_and_static_complete';save_json(RESULT,result)


if __name__=='__main__':
    try:main()
    except Exception as error:status('failed_requires_review',error=repr(error));raise
