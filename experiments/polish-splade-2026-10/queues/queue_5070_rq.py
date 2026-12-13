"""Release priority R0 -> conditional R1 -> FAQ controls -> resume unchanged S1."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT,EXP,PYTHON,save_json,digest,now
import queue_5070_followup as f
import rq_rerank_5070 as r0
from rq_policy_5070 import arm_wins
from queue_5070_query_policy import measurement_bias_grid

RESULT=EXP/'results/data/rq-results-20261113.json'
PLAN=ROOT/'logs/mlm-rq-20261113-plan.json'


def disk(required, action):
    while min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(f.CACHE).free)<required:
        f.status('waiting_disk',next_action=action,required_free_bytes=required,
                 free_bytes=min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(f.CACHE).free),
                 S1_checkpoint='preserved at1250; no data deleted')
        time.sleep(30)


def install_teachers(plan):
    from huggingface_hub import snapshot_download
    needed=[]
    for model in plan['teachers']:
        if model['requires_size_approval']:
            raise ValueError('Model exceeds3GB; explicit user approval required: '+model['id'])
        try:
            snapshot=snapshot_download(model['id'],revision=model['revision'],allow_patterns=model['allow_patterns'],local_files_only=True)
            if not all((Path(snapshot)/name).is_file() for name in model['allow_patterns']):
                needed.append(model)
        except Exception:
            needed.append(model)
    disk(f.MIN_FREE_DISK_BYTES+sum(model['download_bytes'] for model in needed)+3_000_000_000,'R0 teachers and retrieval')
    for model in needed:
        snapshot_download(model['id'],revision=model['revision'],allow_patterns=model['allow_patterns'])
    save_json(ROOT/'logs/rq-teachers-ready-20261113.json',{'time':now(),'teachers':plan['teachers']})


def register(tag, plan):
    name='rq-'+tag
    manifest=json.loads(f.MANIFEST.read_text())
    original=json.loads((ROOT/'logs/mlm-stage2-20261111-manifest.json').read_text())['specs']['t1-b']
    config=plan['configs'][tag]
    spec={'tag':name,'config':config['config'],'config_sha256':config['config_sha256'],
          'data':config['data'],'start':original['start'],'start_sha256':original['start_sha256'],
          'run_name':'arm-rq-20261113-'+tag,'epochs':2,'batch_size':2,'accumulation':16,'quarter_measurements':False}
    if name in manifest['specs'] and manifest['specs'][name]!=spec:
        raise ValueError('Frozen RQ spec changed')
    manifest['specs'][name]=spec
    save_json(f.MANIFEST,manifest)
    return name


def measured(model,tag,env):
    variants=[]
    for threshold in measurement_bias_grid():
        path=model if threshold==0 else f.measurements.shifted_export(model,f.CACHE/tag/f'bias-{threshold:.2f}',threshold)
        label=f'{tag}-bias{threshold:.2f}'
        density=f.measurements.density(path,label,env)
        form={'threshold':threshold,'model':str(path),'density':density}
        variants.append(form)
        if density['mean']>410:continue
        cost=f.measurements.cost(path,label,env)
        form['cost']=cost
        if cost['metrics']['postings_per_query']>16807:continue
        return {'selected':form,'variants':variants,'cost':cost,
                'tiny10':f.measurements.evaluate(path,label,'tiny10',env),
                'heldout8':f.measurements.evaluate(path,label,'heldout8',env)}
    raise ValueError('No RQ form meets density and postings budget')


def report(result,plan):
    rows=[('T1-B',plan['control'])]+[(tag,arm) for tag,arm in result.get('arms',{}).items()]
    lines=['# R/Q: wyniki i odczyt','','| Model | tiny10 | heldout8 | postings/query |','|---|---:|---:|---:|']
    for label,arm in rows:
        lines.append(f"| {label} | {arm['tiny10']['score']:.4f} | {arm['heldout8']['score']:.4f} | {arm['cost']['metrics']['postings_per_query']:.2f} |")
    for tag,comparison in result.get('comparisons',{}).items():
        lines+=['',tag+': '+json.dumps(comparison,ensure_ascii=False)]
    lines+=['','## Per zadanie','','| Model | Zbiór | Zadanie | nDCG@10 |','|---|---|---|---:|']
    for label,arm in rows:
        for taskset in ('tiny10','heldout8'):
            for task,value in json.loads(Path(arm[taskset]['file']).read_text())['tasks'].items():
                lines.append(f'| {label} | {taskset} | {task} | {value:.4f} |')
    lines+=['','W Q porównujemy faqH do faqR. Tabela zawiera też arguana i fiqa. Jeżeli dawka trudnych FAQ jest mniejsza, wynik jest również różnicą dawki. Tiny10 posłużyło do wyboru nauczyciela R0; przy R1 ważniejszy jest heldout8.']
    (EXP/'results/summary_5070_RQ_20261113.md').write_text('\n'.join(lines)+'\n')


def supervisor():
    import fcntl
    os.chdir(ROOT)
    priority=json.loads((ROOT/'logs/mlm-rq-priority-20261113.json').read_text())
    if priority['status']!='S1_suspended_at_1250_for_RQ':
        raise ValueError('S1 quarter not yet safely preserved')
    plan=json.loads(PLAN.read_text())
    f.bind_measurements()
    f.__file__=str(Path(__file__).with_name('queue_5070_s1_worker.py'))
    env=dict(os.environ,WANDB_MODE='disabled',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',
             PYTHONPATH=str(ROOT),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             PIRB_DTYPE='fp16',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
             REGIMES_ROOT=str(EXP/'results-regimes'),RESULTS_ROOT=str(EXP/'results'))
    javas=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
    if javas:
        env['JAVA_HOME']=str(javas[0]);env['PATH']=str(javas[0]/'bin')+os.pathsep+env['PATH']
    result=json.loads(RESULT.read_text()) if RESULT.exists() else {'started_at':now(),'arms':{},'comparisons':{}}
    with (ROOT/'logs/rq-20261113.lock').open('a') as own,(ROOT/'logs/gpu_5070.lock').open('a') as gpu:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if result.get('status')!='RQ_completed_resume_S1':
            install_teachers(plan)
        if not r0.RESULT.exists():
            try:r0.prepare_candidates()
            except FileNotFoundError:
                r0.retrieve_candidates(f,env)
            f.command([str(PYTHON),str(Path(__file__).with_name('rq_rerank_5070.py'))],'rq-R0-rerank',env)
        r0_result=json.loads(r0.RESULT.read_text())
        result['R0']=r0_result['decision'];save_json(RESULT,result)
        for tag in ('rr','faqR','faqH'):
            if tag in result['arms']:continue
            if tag in ('faqR','faqH'):
                selection=json.loads((EXP/'results/data/faq-selection-20261113.json').read_text())
                if selection.get('skip_Q'):
                    result['Q_skipped']={'N':selection['target_rows'],'reason':'Approved rule: fewer than5000 eligible matched rows'}
                    save_json(RESULT,result)
                    continue
            if tag=='rr' and not r0_result['decision']['run_R1']:
                result['R1_skipped']='No reranker ensemble gain>=1 versus current proxy';save_json(RESULT,result)
                continue
            if tag=='faqH':
                while True:
                    selection=json.loads((EXP/'results/data/faq-selection-20261113.json').read_text())
                    choice=ROOT/'logs/rq-faqH-choice-20261113.json'
                    if selection['ready_for_faqH'] or choice.exists():break
                    f.status('waiting_user_faqH_selection',reason='7808 rows do not satisfy all matching constraints; no silent relaxation')
                    time.sleep(30)
            disk(f.MIN_FREE_DISK_BYTES,'prepare/train '+tag)
            f.command([str(PYTHON),str(f.KITCHEN/'build_rq_rows_5070.py'),str(ROOT),tag],'rq-prepare-'+tag,env)
            name=register(tag,plan)
            trained=f.train(name,env)
            result['arms'][tag]=measured(Path(trained['final']),name,env)
            reference=result['arms']['faqR'] if tag=='faqH' else plan['control']
            comparison=arm_wins(result['arms'][tag],reference)
            comparison['reference']='faqR' if tag=='faqH' else 'T1-B'
            comparison['postings_ratio']=result['arms'][tag]['cost']['metrics']['postings_per_query']/reference['cost']['metrics']['postings_per_query']
            comparison['cost_readout']='Assess alongside front; quality threshold alone does not establish equal-cost win'
            if tag=='faqH':
                deltas={}
                for taskset in ('tiny10','heldout8'):
                    scores=json.loads(Path(result['arms'][tag][taskset]['file']).read_text())['tasks']
                    base_scores=json.loads(Path(reference[taskset]['file']).read_text())['tasks']
                    deltas.update({task:value-base_scores[task] for task,value in scores.items()})
                groups={name:{task:delta for task,delta in deltas.items() if predicate(task)} for name,predicate in [
                    ('FAQ',lambda task:'faq' in task.lower()),('arguana',lambda task:'arguana' in task.lower()),
                    ('fiqa',lambda task:'fiqa' in task.lower()),('other',lambda task:not any(k in task.lower() for k in ('faq','arguana','fiqa'))) ]}
                comparison['group_task_deltas']=groups
                comparison['group_mean_deltas']={name:sum(values.values())/len(values) if values else None for name,values in groups.items()}
                comparison['equal_FAQ_dose']=json.loads((EXP/'results/data/faq-selection-20261113.json').read_text())['target_rows']
                comparison['FAQ_alternative_rule']='Assess clear FAQ gains with no meaningful losses elsewhere; exact task deltas supplied, no invented significance threshold'
            result['comparisons'][tag]=comparison
            if tag=='rr' and comparison['both_ge_0_2']:
                result['R1_proposal_only']='Consider larger scored top60 with per-epoch sampling and MarginMSE*.05; do not launch'
            save_json(RESULT,result);report(result,plan)
        result.update(status='RQ_completed_resume_S1',finished_at=now());save_json(RESULT,result)
    # Release GPU lock before the existing S1 supervisor acquires it.
    from queue_5070_d_s1 import supervisor as resume_s1
    resume_s1()


if __name__=='__main__':
    try:supervisor()
    except Exception as exc:
        f.status('failed',plan='RQ',error=str(exc))
        raise
