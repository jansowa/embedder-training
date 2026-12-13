"""Nine explicitly requested ALBERT benchmarks, one corpus at a time."""
import fcntl,json,math,os,shutil,subprocess,time
from pathlib import Path
import queue_5070_release_paired as paired
from queue_5070_p1_train import ROOT,EXP,PYTHON,save_json,digest,now
from queue_5070_release_reference import extract_scores

TASKS={'hotpotqa-pl','poleval-2022-dev-0-wiki-trivia','poleval-2022-test-A-wiki-trivia','poleval-2022-test-B-wiki-trivia','msmarco-pl','nq-pl','dbpedia-pl','maupqa-mqa','poleval-2022-test-B-legal-questions'}
STATE=ROOT/'logs/albert-release-20261118-state.json'
RESULT=EXP/'results/data/albert-release-20261118.json'
CACHE=ROOT/'cache/albert-release-20261118'
APPROVAL=ROOT/'logs/albert-benchmark-cleanup-approval-20261118.json'

def status(state,**kw):save_json(STATE,dict(status=state,time=now(),pid=os.getpid(),**kw))

def main():
    os.chdir(ROOT);CACHE.mkdir(exist_ok=True)
    with (ROOT/'logs/gpu_5070.lock').open('a') as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        model=Path(json.loads((ROOT/'logs/albert-release-20261118-assets.json').read_text())['model'])
        smoke=json.loads((EXP/'results/data/albert-release-smoke-20261118.json').read_text());assert smoke['finite'] and smoke['model']==str(model)
        weights=digest(model/'model.safetensors')
        plan=json.loads((ROOT/'logs/release-reference-20261113-plan.json').read_text())
        assert digest(Path(plan['public_config']))==plan['public_config_sha256']
        result=json.loads(RESULT.read_text()) if RESULT.exists() else dict(model=str(model),weights_sha256=weights,taskset=plan['public_config'],taskset_sha256=plan['public_config_sha256'],requested_tasks=sorted(TASKS),regime='quantized',tasks={},cleanup=[])
        assert result['weights_sha256']==weights and set(result['requested_tasks'])==TASKS
        paired.STATE=STATE;paired.CACHE=CACHE
        env=dict(os.environ,WANDB_MODE='disabled',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PIRB_STORE_DOCVECTORS='0')
        java=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
        if java:env['JAVA_HOME']=str(java[0]);env['PATH']=str(java[0]/'bin')+os.pathsep+env['PATH']
        for group in sorted(plan['groups'],key=lambda g:g['passages_bytes']):
            tasks=[t for t in group['tasks'] if t in TASKS]
            if not tasks:continue
            directory=CACHE/group['name'];directory.mkdir(exist_ok=True)
            for task in tasks:
                if task in result['tasks']:continue
                existing=sum(p.stat().st_size for p in directory.rglob('*') if p.is_file() and not p.is_symlink())
                required=max(4_000_000_000,4_000_000_000+18*group['passages_bytes']-existing)
                while paired.free()<required:
                    status('waiting_disk',task=task,required_bytes=required,free_bytes=paired.free());time.sleep(30)
                config=directory/'models.json';task_config=directory/'tasks.json';raw=directory/('results-'+task+'.json')
                save_json(config,[dict(name=str(model),type='splade',fp16=True,quantize_queries=True,max_seq_length=512,batch_size=8,threads=6)])
                save_json(task_config,group['definitions'])
                if not raw.exists():
                    paired.run([str(PYTHON),str(ROOT/'scripts/run_pirb.py'),str(ROOT/'third_party/pirb/run_benchmark.py'),'--models_config',str(config),'--benchmark_config',str(task_config),'--data_dir',str(ROOT/'third_party/pirb/data'),'--cache_dir',str(directory/'cache'),'--scope',task,'--results_json',str(raw)],'albert-'+task,env)
                result['tasks'].update(extract_scores(json.loads(raw.read_text()),[task]))
                result.update(n_tasks=len(result['tasks']),complete=set(result['tasks'])==TASKS,updated_at=now())
                result['mean_ndcg_at10']=sum(result['tasks'].values())/len(TASKS) if result['complete'] else None
                save_json(RESULT,result);status('task_completed',task=task,completed=len(result['tasks']),total=9)
            cache=directory/'cache'
            if cache.exists() and APPROVAL.exists() and json.loads(APPROVAL.read_text()).get('approved',False):
                assert all(t in result['tasks'] and math.isfinite(result['tasks'][t]) for t in tasks)
                for t in tasks:assert abs(extract_scores(json.loads((directory/('results-'+t+'.json')).read_text()),[t])[t]-result['tasks'][t])<1e-9
                assert digest(model/'model.safetensors')==weights
                actual=cache.resolve();allowed=Path('/home/jsowa/work/embedder-training-5070/cache/albert-release-20261118')/group['name']/'cache'
                assert actual==allowed and not cache.is_symlink()
                protected={str(p):digest(p) for p in directory.iterdir() if p.is_file()}
                size=sum(p.stat().st_size for p in actual.rglob('*') if p.is_file() and not p.is_symlink())
                entry=dict(path=str(actual),bytes=size,deleted=False,protected_sha256=protected)
                result['cleanup'].append(entry);save_json(RESULT,result)
                shutil.rmtree(actual)
                assert all(digest(Path(p))==h for p,h in protected.items())
                entry.update(deleted=True,verified=True);save_json(RESULT,result)
        status('complete',completed=9,result=str(RESULT))

if __name__=='__main__':
    try:main()
    except Exception as error:status('failed_requires_review',error=repr(error));raise
