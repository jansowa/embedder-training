"""ALBERT document indexes searched with the released static K6 query table."""
import fcntl
import json
import os
from pathlib import Path

import benchmark_static_k6_20261121 as jobs
from queue_5070_p1_train import ROOT, EXP, save_json, now

jobs.MODEL=Path('/mnt/d/work/albert/unpacked-20261118/arm-hl-dqf-full-s3n5kj-r2d3-bias020')
jobs.BASE=ROOT/'cache/regimes/albert-static-k6-20261122'
jobs.STATE=ROOT/'logs/benchmark-albert-static-k6-20261122-state.json'
jobs.RESULT=EXP/'results/data/benchmark-albert-static-k6-20261122.json'
jobs.LOG_PREFIX='albert-static-k6-20261122'
TASKS=['dbpedia-pl','hotpotqa-pl','msmarco-pl','poleval-2022-dev-0-wiki-trivia',
       'poleval-2022-test-A-wiki-trivia','poleval-2022-test-B-wiki-trivia']
MODEL_SHA='4a772dc22e0ceecd176c10d3a893cde2332253ba7592a2ee4c4ca2e6527e1e58'

def main():
    jobs.BASE.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/benchmark-albert-static-k6-20261122.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert jobs.sha(jobs.MODEL/'model.safetensors')==MODEL_SHA
        assert jobs.sha(jobs.TABLE/'static_query.safetensors')==jobs.TABLE_SHA
        # This hybrid is meaningful only with the exact same vocabulary IDs.
        from transformers import AutoTokenizer
        doc=AutoTokenizer.from_pretrained(str(jobs.MODEL),local_files_only=True)
        query=AutoTokenizer.from_pretrained(str(jobs.TABLE),local_files_only=True)
        assert doc.get_vocab()==query.get_vocab(), 'ALBERT/static vocabulary mismatch'
        result=json.loads(jobs.RESULT.read_text()) if jobs.RESULT.exists() else dict(
            started=now(),document_model=str(jobs.MODEL),document_sha256=MODEL_SHA,
            static_query_model=str(jobs.TABLE),static_sha256=jobs.TABLE_SHA,
            requested_tasks=TASKS,scores={},errors={},skipped={},before=jobs.disk())
        save_json(jobs.RESULT,result)
        jobs.status('waiting_gpu',**jobs.disk())
        env=dict(os.environ,PIRB_STATIC_QUERY_MODEL=str(jobs.TABLE),PIRB_STORE_DOCVECTORS='0',
                 PIRB_STATIC_QUERY_LOADER='/mnt/d/work/enkoder-statyczny/st-soup-v20-dqf-bias015-static-phr2-k8-kd-r2-mw020/static_query_expansion.py',
                 WANDB_MODE='disabled',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',
                 TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        java=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
        if java:env.update(JAVA_HOME=str(java[0]),PATH=str(java[0]/'bin')+os.pathsep+env['PATH'])
        groups=json.loads((ROOT/'logs/release-reference-20261113-plan.json').read_text())['groups']
        selected=[]
        for task in TASKS:
            group=next(g for g in groups if task in g['tasks'])
            if group['name'] not in [g['name'] for g in selected]:selected.append(group)
        with (ROOT/'logs/gpu_5070.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            for group in selected:
                directory=jobs.BASE/group['name']
                try:
                    for task in [t for t in TASKS if t in group['tasks']]:
                        if task in result['scores']:continue
                        existing=any((directory/'cache').rglob('segments_*'))
                        try:
                            score=jobs.benchmark(task,group,env,result,reuse=existing)
                            if score is not None:
                                result['scores'][task]=score
                                result['errors'].pop(task,None);result['skipped'].pop(task,None)
                            save_json(jobs.RESULT,result)
                        except Exception as error:
                            result['errors'][task]=repr(error);save_json(jobs.RESULT,result)
                            jobs.cleanup(directory)
                finally:jobs.cleanup(directory)
        result.update(finished=now(),after_cleanup=jobs.disk(),complete=set(result['scores'])==set(TASKS))
        if result['complete']:result['mean6']=sum(result['scores'].values())/6
        save_json(jobs.RESULT,result)
        jobs.status('complete' if result['complete'] else 'incomplete',result=str(jobs.RESULT),**jobs.disk())

if __name__=='__main__':
    try:main()
    except Exception as error:jobs.status('requires_review',error=repr(error));raise
