"""Task-first fact20 ablation; preserve results before deleting only own cache."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

R = Path(__file__).resolve().parents[3]
EXP = R/'experiments/polish-splade-2026-10'
OUT = R/'results/fact20-20261128'
CACHE = R/'runs/fact20-20261128-cache'
INDEX = R/'cache/fact20-20261128-native-indexes'
STATE = R/'logs/fact20-20261128-state.json'
REPORT = R/'results/fact20_in_domain_5070.md'
P = R/'datasets/transfer/transfer-5070-20261128-fact20/models'
MODELS = {
 'D': (P/'arm-dense-kl-n5kj-mined-dose3-ens400-r2v12-bias015', 'eaeb87e0b1a85d8ab55c245b466f48380efaa5f80f158fcf4f2975ffdd1c7574'),
 'F': (P/'arm-dense-kl-n5kj-mined-dose3-fact20-ens400-r2v12-bias014', '7541f39cee9a12e2e24b520f1036c27184eb72da4259551c9662bed1180d5e4e'),
 'Q': (P/'soup-v20-dq-bias015', '6f4f9973f6608f95aae5e7ad1afc887ca02cb554182fab42ce3623c5398f01d5'),
 'QF': (R/'datasets/transfer/unpacked-5070-20261114/release-20261113/full/soup-v20-dqf-bias015', 'f54097ea44e47c0d56e060b9b48fa96f789b419a5012996d7602c22ae5ee3e4e')}
GROUPS = [('nq-pl','nqpl',['nq-pl'],80), ('hotpotqa-pl','hotpotqapl',['hotpotqa-pl'],65),
 ('poleval-2022-wiki-trivia','wikitrivia',['poleval-2022-dev-0-wiki-trivia','poleval-2022-test-A-wiki-trivia','poleval-2022-test-B-wiki-trivia'],75),
 ('dbpedia-pl','dbpediapl',['dbpedia-pl'],65)]
DEFINITION = dict(type='splade',fp16=True,quantize_queries=True,max_seq_length=512,batch_size=8,threads=6)

def now():
    return datetime.now(ZoneInfo('Europe/Warsaw')).isoformat(timespec='seconds')

def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def status(value,**kw):
    save(STATE,dict(status=value,time=now(),pid=os.getpid(),**kw))

def git(*args):
    return subprocess.check_output(['git',*args],cwd=R,text=True).strip()

def report(data, state):
    lines=['# fact20 — PIRB 5070','',f'Stan: {state}; aktualizacja {now()}.',
     '', 'nDCG@10 w skali 0–100. Różnice w punktach. Brak interpretacji.', '',
     '| Zadanie | D | F | F − D | Q | QF | QF − Q |','|---|---:|---:|---:|---:|---:|---:|']
    for _,_,tasks,_ in GROUPS:
        for task in tasks:
            scores={m:data['models'][m].get(task,{}).get('score') for m in MODELS}
            vals=[scores['D'],scores['F'],None if scores['D'] is None or scores['F'] is None else scores['F']-scores['D'],
                  scores['Q'],scores['QF'],None if scores['Q'] is None else scores['QF']-scores['Q']]
            lines.append('| '+task+' | '+' | '.join('—' if v is None else f'{v:.2f}' for v in vals)+' |')
    lines+=['','| Model | Zadanie | Wymiary/doc | Wymiary/query | Postings/query¹ | Czas przebiegu [h] | JSON |',
            '|---|---|---:|---:|---:|---:|---|']
    for label in MODELS:
        for task,row in data['models'][label].items():
            stats=row.get('stats',{})
            vals=[stats.get(k) for k in ('dimensions_per_document','dimensions_per_query','postings_per_query')]
            vals.append(None if row.get('wall_seconds') is None else row['wall_seconds']/3600)
            lines.append(f'| {label} | {task} | '+' | '.join('brak' if v is None else f'{v:.2f}' for v in vals)+f" | `{row['json']}` |")
    lines+=['','¹ Suma częstości dokumentowych aktywnych terminów skwantyzowanego zapytania; nie jest pomiarem faktycznie odwiedzonych postings. Statystyki zbierane podczas istniejącego kodowania GPU, bez pomiarów czasu CPU. Wiki-trivia: czas pierwszego splitu obejmuje kodowanie i budowę wspólnego indeksu; kolejne splity korzystają z tego samego indeksu.',
     '', 'QF: zachowane wyniki 17–18.11, bez ponownej ewaluacji. Brak gęstości w historycznych JSON-ach; nie podstawiano wartości z 3060.',
     '', 'Porównano: historyczny zbiorczy release-package-20261114.json (regime=quantized i SHA QF), surowe full-results-*.json oraz full-models.json/full-paired-models.json dla czterech korpusów. Konfiguracja zgodna: fp16=true, quantize_queries=true, max_seq_length=512, batch_size=8, threads=6. Reflog third_party/pirb potwierdza nieprzerwany HEAD 8d60e6d9f1d60e4aca47f11dc2157d6ba5c27f9a od 05.11.2026, także w dniach 17–18.11. Lokalne pominięcie storeDocvectors jest zgodne z historycznym runnerem; kontrola identyczności rankingów: experiments/polish-splade-2026-10/results/data/lucene-no-docvectors-validation-20261117.json.',
     '', 'Ustawienia nowych przebiegów: '+json.dumps(DEFINITION)+'. PIRB_STORE_DOCVECTORS=0; ten sam loader fp16/device_map=cpu. Każde ładowanie sprawdza bitową zgodność lm_head.bias z zapisanym tensorem po konwersji fp16.',
     '', 'Szacunki przed startem, D/F/Q: NQ 7,2 h; HotpotQA 10,0 h; wiki-trivia 14,0 h; DBpedia 8,1 h. Razem około 39–40 h. NQ: Reading passages 1:21:33 z logs/reranker-20261114-release-full-nq-pl.log plus udane indeksowanie około 58 min i 1 min wyszukiwania. HotpotQA: logs/release-paired-full-hotpotqa-pl.log około 3,34 h/model. Wiki-trivia: logs/release-paired-full-poleval-2022-*-wiki-trivia.log około 4,68 h/model. DBpedia: kodowanie 1:39:36 z logs/reranker-20261114-release-full-dbpedia-pl.log plus udane indeksowanie i wyszukiwanie około 1,05 h z logs/release-paired-full-dbpedia-pl.log. Czasy obejmują części z logów 17–18.11 oraz wcześniejsze kodowanie NQ z 16.11.',
     '', 'Cache nowych indeksów: runs/fact20-20261128-cache bezpośrednio na C:, poza VHDX. Usuwany dopiero po zachowaniu pełnych wyników modelu dla korpusu i statystyk. Kontrola miejsca przed każdym modelem opiera się na fizycznym /mnt/c, z rezerwą 10 GiB. Brak przerywania kroku z powodu spadku miejsca; kolejny przebieg nie wystartuje poniżej wymaganego zapasu.',
     '', 'Preflight dysku i commitów: `results/fact20-20261128/preflight.json`. Zbiorcze wyniki i czasy: `results/fact20-20261128/aggregate.json`. Stan: `logs/fact20-20261128-state.json`.',
     '',f"Commit repo: `{data['repo_commit']}`; PIRB: `{data['pirb_commit']}`. Lokalne zmiany kodu zapisano w preflight.json; kopia diffów obok.", '', 'Modele i SHA256 model.safetensors:','']
    lines += ['', 'Aktualizacja 29.11: pierwszy przebieg D/NQ zatrzymał się po zakończeniu indeksowania przy zmianie nazwy katalogu Lucene na DrvFS (PermissionError). Vendorowy handler usunął tymczasowy indeks; zakodowane dokumenty zostały. Wznowienie wykorzystuje te dokumenty i odbudowuje tylko indeks. Od tej chwili katalogi indeksów Lucene są na natywnym ext4: cache/fact20-20261128-native-indexes, natomiast duże pliki wektorów nadal bezpośrednio na C:. Obydwa własne cache są usuwane po zapisaniu wyniku. To zastępuje wcześniejsze stwierdzenie, że cały cache jest na C:. Czasy w tabeli obejmują wszystkie próby danego modelu/zadania, z pominięciem przerwy między próbami; szczegóły każdej próby są w aggregate.json.', '']
    for m,(p,h) in MODELS.items():lines.append(f'- {m}: `{p.relative_to(R)}` — `{h}`')
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(REPORT)
    if state=='etap 2 zakończony':shutil.copy2(REPORT,OUT/'intermediate-after-stage2.md')

def main():
    os.chdir(R);OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);INDEX.mkdir(parents=True,exist_ok=True)
    with (R/'logs/fact20-20261128.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=json.loads(STATE.read_text()) if STATE.exists() else {}
        status('preflight')
        for label,(p,h) in MODELS.items():
            assert sha(p/'model.safetensors')==h, 'SHA mismatch: '+label
        pirb=git('-C','third_party/pirb','rev-parse','HEAD')
        assert pirb=='8d60e6d9f1d60e4aca47f11dc2157d6ba5c27f9a'
        reflog=git('-C','third_party/pirb','reflog','--date=iso')
        assert 'HEAD@{2026-11-05 20:06:50 +0100}' in reflog
        aggregate=OUT/'aggregate.json'
        data=json.loads(aggregate.read_text()) if aggregate.exists() else dict(models={m:{} for m in MODELS},cleanup=[],repo_commit=git('rev-parse','HEAD'),pirb_commit=pirb)
        if 'attempts' not in data:
            data['attempts'] = [dict(model='D',task='nq-pl',started='2026-11-28T21:37:31+01:00',finished='2026-11-29T00:21:00+01:00',wall_seconds=9809,returncode=1,error='DrvFS index directory rename PermissionError')] if (R/'logs/fact20-20261128-D-nq-pl.log').exists() else []
        if previous.get('status')=='running' and not any(a['started']==previous['started'] for a in data['attempts']):
            last_log=Path(previous['log'])
            finished=datetime.fromtimestamp(last_log.stat().st_mtime,ZoneInfo('Europe/Warsaw'))
            elapsed=(finished-datetime.fromisoformat(previous['started'])).total_seconds()
            data['attempts'].append(dict(model=previous['model'],task=previous['task'],started=previous['started'],finished=finished.isoformat(),wall_seconds=max(0,elapsed),returncode=None,error='Worker disappeared with WSL session; duration through last log update'))
        for name,_,tasks,_ in GROUPS:
            old=R/'cache/release-package-20261114'/name
            config=next(old.glob('full*models.json'))
            definition=json.loads(config.read_text())[0]
            assert {k:v for k,v in definition.items() if k!='name'}==DEFINITION
            for task in tasks:
                raw=old/f'full-results-{task}.json'
                score=json.loads(raw.read_text())['results'][0][task]
                data['models']['QF'][task]=dict(score=score,json=str(raw.relative_to(R)),source='2026-11-17/18',stats={})
        disk={}
        for p in ['cache','models','runs','third_party/pirb/cache']:
            target=(R/p).resolve()
            disk[p]=dict(resolved=str(target),df=subprocess.check_output(['df','-h',str(target)],text=True))
        for name,args in [('repo',['diff']),('pirb',['-C','third_party/pirb','diff'])]:
            (OUT/f'{name}-working-tree.diff').write_text(git(*args))
        save(OUT/'preflight.json',dict(time=now(),disk=disk,physical_c_free_bytes=shutil.disk_usage('/mnt/c').free,
             repo_commit=data['repo_commit'],pirb_commit=pirb,pirb_reflog=reflog,definition=DEFINITION,
             repo_status=git('status','--short'),pirb_status=git('-C','third_party/pirb','status','--short')))
        save(aggregate,data);report(data,'przygotowano; start NQ')
        env=dict(os.environ,WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',
                 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PIRB_STORE_DOCVECTORS='0',ORPHAN_GUARD_EXEMPT='1')
        java=list((Path.home()/'opt').glob('jdk-21*'))+list(Path('/usr/lib/jvm').glob('*21*'))
        if java:env.update(JAVA_HOME=str(java[0]),PATH=str(java[0]/'bin')+os.pathsep+env['PATH'])
        with (R/'logs/gpu_5070.lock').open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            status('loader_smoke')
            subprocess.run([str(R/'.venv/bin/python'),str(R/'scripts/fact20_loader_smoke.py')],cwd=R,env=env,check=True)
        for stage,(name,taskfile,tasks,budget) in enumerate(GROUPS,1):
            for label in ('D','F','Q'):
                directory=OUT/name/label;directory.mkdir(parents=True,exist_ok=True)
                cache=CACHE/name/label
                native_index=INDEX/name/label
                assert cache.resolve()==cache and cache.is_relative_to(R/'runs')
                if all(t in data['models'][label] for t in tasks):continue
                existing=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file() and not p.is_symlink()) if cache.exists() else 0
                required=max(10*2**30,(budget+10)*2**30-existing)
                if min(shutil.disk_usage('/mnt/c').free,shutil.disk_usage(INDEX).free) < required:
                    status('waiting_disk',stage=stage,model=label,required_gib=budget+10)
                    report(data,f'przed etapem {stage}: brak miejsca');return
                config=directory/'models.json';save(config,[dict(name=str(MODELS[label][0]),**DEFINITION)])
                for task in tasks:
                    if task in data['models'][label]:continue
                    raw=directory/f'{task}.json';stats=directory/f'{task}-stats.json'
                    log=R/f'logs/fact20-20261128-{label}-{task}.log'
                    jobenv=dict(env,FACT20_STATS=str(stats),FACT20_DOCFREQ=str(directory/'doc-frequencies.json'),FACT20_CACHE=str(cache),FACT20_INDEX_ROOT=str(native_index))
                    argv=[str(R/'.venv/bin/python'),str(R/'scripts/run_pirb_fact20.py'),str(R/'third_party/pirb/run_benchmark.py'),
                          '--models_config',str(config),'--benchmark_config',str(R/f'configs/pirb_tasks/{taskfile}.json'),
                          '--data_dir',str(R/'third_party/pirb/data'),'--cache_dir',str(cache),'--scope',task,'--results_json',str(raw)]
                    with (R/'logs/gpu_5070.lock').open('a') as gpu:
                        status('waiting_gpu',stage=stage,model=label,task=task)
                        fcntl.flock(gpu,fcntl.LOCK_EX)
                        started=now();tick=time.monotonic()
                        with log.open('a') as output:
                            child=subprocess.Popen(argv,cwd=R,env=jobenv,stdout=output,stderr=subprocess.STDOUT)
                            status('running',stage=stage,model=label,task=task,worker_pid=child.pid,log=str(log),started=started)
                            code=child.wait()
                        elapsed=time.monotonic()-tick
                        data['attempts'].append(dict(model=label,task=task,started=started,finished=now(),wall_seconds=elapsed,returncode=code))
                        save(aggregate,data)
                        if code:
                            report(data,f'błąd {label}/{task}; zachowano cache')
                            raise RuntimeError(f'{label}/{task} failed ({code}); preserved cache; see {log}')
                    score=json.loads(raw.read_text())['results'][0][task]
                    assert math.isfinite(score)
                    total_elapsed=sum(a['wall_seconds'] for a in data['attempts'] if a['model']==label and a['task']==task)
                    row=dict(score=score,json=str(raw.relative_to(R)),stats=json.loads(stats.read_text()),wall_seconds=total_elapsed,last_attempt_wall_seconds=elapsed,started=started,finished=now(),model_sha256=MODELS[label][1])
                    data['models'][label][task]=row
                    save(aggregate,data);report(data,f'etap {stage}, zapisano {label}/{task}')
                assert all(t in data['models'][label] for t in tasks)
                assert sha(MODELS[label][0]/'model.safetensors')==MODELS[label][1]
                if cache.exists():
                    assert cache.resolve()==cache and cache.is_relative_to(CACHE) and not cache.is_symlink()
                    data['cleanup'].append(dict(path=str(cache),time=now(),results_saved=True))
                    save(aggregate,data);shutil.rmtree(cache)
                if native_index.exists():
                    actual=native_index.resolve();allowed=INDEX.resolve()
                    assert actual.is_relative_to(allowed) and actual!=allowed and not native_index.is_symlink()
                    data['cleanup'].append(dict(path=str(actual),time=now(),results_saved=True))
                    save(aggregate,data);shutil.rmtree(actual)
            assert all(t in data['models'][m] for t in tasks for m in MODELS)
            report(data,'etap 2 zakończony' if stage==2 else f'etap {stage} zakończony')
        status('complete');save(aggregate,data);report(data,'zakończono')

if __name__=='__main__':
    try:main()
    except Exception as error:
        status('failed',error=repr(error));raise
