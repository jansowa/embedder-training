"""Approved W-met plan; only missing diagnostic is cycle-1 versus 3060 negatives."""
import fcntl,json,math,os,shutil,statistics,subprocess,sys,time
from pathlib import Path
import yaml
from queue_5070_p1_train import ROOT,EXP,PYTHON,digest,now,save_json
from queue_5070_release_reference import extract_scores
import queue_5070_release_paired as jobs

P=Path('/mnt/d/work/splade-124m/pkg-5070-124m-20261119')
BASE=ROOT/'cache/long-msmarco-124m-20261119'
STATE=ROOT/'logs/long-msmarco-124m-20261119-state.json'
REPORT=ROOT/'results/long_stage_124m_progress.md'
SUMMARY=EXP/'results/data/long-msmarco-124m-20261119.json'
CONFIGS=EXP/'configs/long-msmarco-124m-20261119'
COST=ROOT/'cache/pkg-124m-code-20261119/scripts/splade_index_cost_asym.py'
START=P/'models/arm-b1-rc-s1p4'
TEACHER=ROOT/'datasets/transfer/unpacked-5070-20261114/models/soup-v9b'
MINER=P/'tools/kitchen-bridge/splade_mine_and_score.py'

def status(value,**kw):save_json(STATE,dict(status=value,time=now(),pid=os.getpid(),**kw))

def should_run_third(one,two):
    return two['measurement']['tiny10']['score']>one['measurement']['tiny10']['score'] and two['control']['new_negatives_fraction']>=.3

def commit_report(data):
    REPORT.write_text('# Długi etap 124M — MS MARCO\n\nAktualizacja: '+now()+'\n\n'+json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    subprocess.run(['git','add','--',str(REPORT.relative_to(ROOT))],cwd=ROOT,check=True)
    if subprocess.run(['git','diff','--cached','--quiet','--',str(REPORT.relative_to(ROOT))],cwd=ROOT).returncode:
        subprocess.run(['git','commit','-m','Record long-stage 124M experiment progress','--',str(REPORT.relative_to(ROOT))],cwd=ROOT,check=True)

def run(argv,label,env):
    status('running',action=label)
    jobs.run([str(x) for x in argv],label,env)

def mine(student,rows,out,env,limit=0):
    if out.exists() and Path(str(out)+'.mined.json').exists():return
    out.parent.mkdir(parents=True,exist_ok=True)
    argv=[PYTHON,MINER,'--student',student,'--splade-teacher',TEACHER,'--dense-teacher','OPI-PIB/PolDense-400M',
          '--dense-dtype','bf16','--dense-scale','84.19441654567078','--dense-cache',BASE/'dense-cache',
          '--rows',rows,'--output',out,'--device','cuda','--max-seq-length','512','--query-max-length','128',
          '--batch-size','32','--dense-batch-size','32','--seed','42']
    if limit:argv+=['--limit',str(limit)]
    run(argv,'124m-mine-'+out.parent.name+'-'+out.stem,env)

def controls(rows,previous=None):
    sys.path.insert(0,str(MINER.parent));from splade_mine_and_score import positive_mass
    masses=[];flipped=first=total=changed=negatives=0
    prior=previous.open() if previous else None
    with rows.open() as stream:
        for line in stream:
            row=json.loads(line);total+=1
            assert len(row['neg'])==10 and len(row['neg_scores'])==10 and len(row['pos_scores'])==len(row['pos'])
            assert abs(row['dense_scale']-84.19441654567078)<1e-12
            assert all(math.isfinite(v) for v in row['pos_scores']+row['neg_scores'])
            assert not(set(row['pos'])&set(row['neg']))
            masses.append(positive_mass(row['pos_scores'],row['neg_scores']))
            flipped+=max(row['neg_scores'])>min(row['pos_scores']);first+=min(row['pos_student_rank'])==1
            if prior:
                old=json.loads(next(prior));assert row['query']==old['query'] and row['pos']==old['pos']
                changed+=sum(t not in set(old['neg']) for t in row['neg']);negatives+=len(row['neg'])
    if prior:
        assert not prior.readline();prior.close()
    return dict(rows=total,teacher_positive_mass_median=statistics.median(masses),negative_above_positive_fraction=flipped/total,
                miner_positive_first_fraction=first/total,new_negatives_fraction=changed/negatives if negatives else None,
                cycle1_3060_comparison='omitted with user approval; original negative lists absent' if previous is None else None)

def train(tag,start,rows,template,env,gc,profile=False):
    record=BASE/tag/'training.json';record.parent.mkdir(parents=True,exist_ok=True)
    if record.exists():
        saved=json.loads(record.read_text());assert saved['completed'] and digest(Path(saved['final'])/'model.safetensors')==saved['final_sha256'];return saved
    cfg=yaml.safe_load(template.read_text());cfg.update(architectures=[str(start)],train_data=str(rows),runs_dir=str(BASE/tag/'train'),timestamp_output_dir=False)
    # Chaining model paths into generated directory names exceeds NAME_MAX
    # from cycle 2 onwards. Keep the existing cycle-1 resume location intact.
    if not profile and tag!='cycle-1':
        cfg['output_dir']=str(BASE/tag/'train')
    st=cfg['sentence_transformers'];assert st['train_batch_size']==2 and st['gradient_accumulation_steps']==16
    st.update(report_to=[],gradient_checkpointing=gc)
    if profile:st.update(max_steps=16,save_strategy='no',keep_epoch_checkpoints=False)
    else:st.update(save_strategy='steps',save_steps=1000,save_total_limit=1,keep_epoch_checkpoints=False)
    path=CONFIGS/(tag+'.yaml')
    argv=[PYTHON,Path(__file__).with_name('train_124m_worker_20261119.py'),'--config',path,'--record',record]
    # Resume the same cycle/schedule only from an intact last checkpoint.
    checkpoints=sorted((BASE/tag/'train').rglob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    checkpoints=[p for p in checkpoints if (p/'optimizer.pt').exists() and (p/'scheduler.pt').exists() and (p/'trainer_state.json').exists()]
    if checkpoints:
        # Preserve the immutable run configuration. Activation recomputation
        # is a recorded execution override, not a new training schedule.
        original=yaml.safe_load((checkpoints[-1].parent/'resolved_config.yaml').read_text())
        st['gradient_checkpointing']=original['sentence_transformers']['gradient_checkpointing']
        argv+=['--resume',checkpoints[-1],'--activation-checkpointing']
    path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    run(argv,'124m-train-'+tag,env)
    return json.loads(record.read_text())

def measure(tag,raw,env,final=False):
    from safetensors.torch import load_file,save_file
    directory=BASE/tag/'measure';directory.mkdir(parents=True,exist_ok=True)
    chosen=None
    for step in range(31):
        bias=round(step*.05,2);export=directory/f'bias-{bias:.2f}'
        if not export.exists():
            export.mkdir()
            for p in raw.iterdir():
                if p.name=='model.safetensors':continue
                if p.is_file() and p.suffix in ('.pt','.bin','.pth'):continue
                if p.name.startswith('checkpoint-') or p.name=='epoch-checkpoints':continue
                (export/p.name).symlink_to(p,target_is_directory=p.is_dir())
            tensors=load_file(str(raw/'model.safetensors'),device='cpu')
            tensors['lm_head.bias']=tensors['lm_head.bias']-bias
            tensors['lm_head.decoder.bias']=tensors['lm_head.bias'].clone()
            save_file(tensors,str(export/'model.safetensors'),metadata={'format':'pt'})
        cost=directory/f'cost-{bias:.2f}.json'
        if not cost.exists():run([PYTHON,COST,'--doc-model','candidate='+str(export),'--query','candidate='+str(export),'--data-dir',ROOT/'third_party/pirb/data','--threads','2','--output-json',cost],'124m-cost-'+tag+f'-{bias:.2f}',env)
        stats=json.loads(cost.read_text())['symmetric']
        if stats['doc_active_mean']<=410 and stats['postings_per_query']<=16807:
            chosen=dict(model=str(export),bias=bias,cost=stats);break
    assert chosen,'No form within budget in 0.05 steps through 1.50'
    tasksets=['tiny10']+(['heldout8','heldout2_treccovid'] if final else [])
    for taskset in tasksets:
        dest=directory/taskset;dest.mkdir(exist_ok=True);rawresult=dest/'results.json'
        config=dest/'models.json';save_json(config,[dict(name=chosen['model'],type='splade',fp16=True,quantize_queries=True,max_seq_length=512,batch_size=8,threads=6)])
        if not rawresult.exists():run([PYTHON,ROOT/'scripts/run_pirb.py',ROOT/'third_party/pirb/run_benchmark.py','--models_config',config,'--benchmark_config',ROOT/f'configs/pirb_tasks/{taskset}.json','--data_dir',ROOT/'third_party/pirb/data','--cache_dir',dest/'cache','--scope','full','--results_json',rawresult],'124m-eval-'+tag+'-'+taskset,env)
        sys.path.insert(0,str(ROOT/'third_party/pirb'));from data import Benchmark
        expected_ids=[task.task_id for task in Benchmark.from_config(str(ROOT/f'configs/pirb_tasks/{taskset}.json')).tasks]
        tasks=extract_scores(json.loads(rawresult.read_text()),expected_ids)
        expected={'tiny10':10,'heldout8':8,'heldout2_treccovid':1}[taskset]
        assert len(tasks)==expected and all(math.isfinite(v) for v in tasks.values()),tasks
        chosen[taskset]=dict(score=sum(tasks.values())/len(tasks),tasks=tasks,file=str(rawresult))
    if final:
        tasks={k:v for name in tasksets for k,v in chosen[name]['tasks'].items()};assert len(tasks)==19
        chosen.update(mean19=sum(tasks.values())/19,reference_rc_d3_mean19=56.652,reference_d3m_mean19=56.703)
    save_json(directory/'selection.json',chosen);return chosen

def main():
    os.chdir(ROOT);BASE.mkdir(exist_ok=True);CONFIGS.mkdir(parents=True,exist_ok=True)
    while not (ROOT/'logs/presentation-block1-complete-20261119.json').exists():
        statefile=ROOT/'logs/presentation-20261119-state.json'
        state=json.loads(statefile.read_text()) if statefile.exists() else {}
        if state.get('status')=='block1_complete':
            subject=subprocess.check_output(['git','log','-1','--format=%s','--','results/release_benchmark_presentation.md'],cwd=ROOT,text=True).strip()
            if subject=='Add release presentation benchmarks and cost measurements':break
        status('waiting_presentation_block1');time.sleep(30)
    with (ROOT/'logs/gpu_5070.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert TEACHER.is_dir() and START.is_dir()
        jobs.STATE=STATE;jobs.CACHE=BASE
        env=dict(os.environ,WANDB_MODE='disabled',WANDB_DISABLED='true',ORPHAN_GUARD_EXEMPT='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PIRB_STORE_DOCVECTORS='0')
        java=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
        if java:env['JAVA_HOME']=str(java[0]);env['PATH']=str(java[0]/'bin')+os.pathsep+env['PATH']
        result=json.loads(SUMMARY.read_text()) if SUMMARY.exists() else dict(W='met',cycles=[],omitted_only='cycle-1 negative overlap versus 3060',started=now())
        units=sorted((P/'data/msmarco-rc/units').glob('unit-*.jsonl'));assert len(units)==13
        smoke=BASE/'smoke/scored-300.jsonl';mine(START,units[0],smoke,env,300)
        result['smoke_control']=controls(smoke)
        gc=False
        try:profile=train('profile-no-gc',START,smoke,CONFIGS/'cycle-1.yaml',env,False,True)
        except RuntimeError:
            log=(ROOT/'logs/release-paired-124m-train-profile-no-gc.log').read_text()
            if 'out of memory' not in log.lower():raise
            gc=True;profile=train('profile-gc',START,smoke,CONFIGS/'cycle-1.yaml',env,True,True)
        steps=[p for p in profile['steps'][2:] if not p.get('optimizer_step_skipped')];assert steps,'No valid profiled optimizer steps'
        secs=statistics.median(p['gpu_step_ms'] for p in steps)/1000
        # Leave the completed no-GC profile intact, but use activation
        # recomputation for production runs, including checkpoint resumes.
        # A resumed worker previously failed a CUDA allocation after WSL restart.
        gc=True
        result.update(gradient_checkpointing=gc,profile=profile,estimate=dict(gpu_optimizer_step_seconds=secs,rows_per_optimizer_step=32,
            train_hours_per_311080_rows=secs*math.ceil(311080/32)/3600,teacher_mining_hours_not_yet_measured=True))
        save_json(SUMMARY,result);commit_report(result)
        previous=None;start=START
        for cycle in (1,2,3):
            if cycle==3:
                one,two=result['cycles'][:2]
                if not should_run_third(one,two):break
            tag=f'cycle-{cycle}';directory=BASE/tag;directory.mkdir(exist_ok=True)
            outputs=[]
            for unit in units:
                out=directory/(unit.stem+'-scored.jsonl');mine(start,unit,out,env);outputs.append(out)
            merged=directory/'scored-all.jsonl'
            if not merged.exists():
                with merged.open('wb') as target:
                    for out in outputs:
                        with out.open('rb') as source:shutil.copyfileobj(source,target)
            control=controls(merged,previous);assert control['rows']==311080
            save_json(directory/'control-before-training.json',control)
            training=train(tag,start,merged,CONFIGS/f'cycle-{cycle}.yaml',env,gc)
            raw=Path(training['final']);measurement=measure(tag,raw,env)
            value=dict(cycle=cycle,start=str(start),training=training,control=control,measurement=measurement,
                       gain_tiny10_vs_s1p4=measurement['tiny10']['score']-64.62)
            result['cycles']=[r for r in result['cycles'] if r['cycle']!=cycle]+[value]
            save_json(SUMMARY,result);commit_report(result)
            start=raw;previous=merged
        best=max(result['cycles'],key=lambda r:r['measurement']['tiny10']['score'])
        start=Path(best['training']['final']);dose=BASE/'dose3/scored.jsonl';mine(start,P/'data/n5-plus-kj-mined-dose3.jsonl',dose,env)
        result['dose3_control']=controls(dose,P/'data/n5-plus-kj-mined-dose3.jsonl')
        trained=train('dose3',start,dose,CONFIGS/'dose3.yaml',env,gc)
        result.update(best_cycle=best['cycle'],dose3_training=trained,final_measurement=measure('dose3',Path(trained['final']),env,True),completed=now())
        save_json(SUMMARY,result);commit_report(result);status('complete',result=str(SUMMARY))

if __name__=='__main__':
    try:main()
    except Exception as error:status('failed_requires_review',error=repr(error));raise
