"""Write recommendations only; never removes an audited artifact."""
import json
from collections import defaultdict
from pathlib import Path

EXP=Path('/mnt/c/work/embedder-training-v2/experiments/polish-splade-2026-10')
inv=json.loads((EXP/'results/data/disk-inventory-20261113.json').read_text())
detail=json.loads((EXP/'results/data/disk-details-20261113.json').read_text())
translation=json.loads((EXP/'results/data/translation-subsets-20261113.json').read_text())
gib=lambda n:f'{n/2**30:.3f}'
recommend=[]
def add(path,size,group,reason):
    recommend.append(dict(path=path,bytes=size,group=group,reason=reason))

repo=inv['roots']['repository']; wsl=inv['roots']['wsl_training']
for f in repo['large_files']:
    p=f['path']
    if '/datasets/arms/mlm-followup-20261111/' in p and any(p.endswith(x) for x in ('-scored-dense.jsonl','-scored-sparse.jsonl')):
        add(p,f['bytes'],'C: komponenty nauczycieli','Zachować raw, końcowe scored.jsonl i teacher.json. Osobne oceny sparse/dense odtwarzalne przez scoring GPU; nie są identyczne z uśrednionym wynikiem.')
        marker=Path(p+'.complete.json')
        if marker.exists():
            add(str(marker),marker.stat().st_size,'C: komponenty nauczycieli','Znacznik usuwanego komponentu; usunąć razem z komponentem, aby przyszłe odtwarzanie nie odwołało się do nieistniejącego pliku. NIE usuwać głównego scored.jsonl.teacher.json.')
    if '/datasets/arms/rq-20261113/' in p and Path(p).name in {'base-plus-faqR.jsonl','faqR-20000.jsonl','faqH-band-UNMATCHED.jsonl','faqH-matched-PROPOSAL.jsonl'}:
        add(p,f['bytes'],'C: porzucone warianty FAQ','Zastąpione równą dawką 7676; nowe base-plus-faqR-N i base-plus-faqH-N zachować.')
for key in ['.venv-lemma','runs/modernbert-init-n2-repeat-seed45-b8']:
    add(repo['root']+'/'+key,repo['directories'][key],'C: środowisko / nieudany bieg',
        'Nieużywane przez obecną kolejkę; środowisko można odtworzyć z lemma_coverage/requirements.txt.' if key.startswith('.') else 'Bieg zakończony bez żądanego final; summary_5070_init.md potwierdza early stop/training failure. Zachować notatki i wyniki poza runs.')
for group in detail['duplicates']:
    for p in group['paths']:
        if '/cache/filtered_datasets/' in p:
            add(str(Path(p).parent),group['bytes_each'],'WSL: potwierdzone kopie danych','Identyczny SHA-256 z drugim plikiem wymienionym w disk-details. Usunięcie cache nie usuwa źródła.')
        if '/datasets/transfer/stage2-20261111/' in p:
            add(p,group['bytes_each'],'C: kopia transferowa','Identyczny SHA-256 jak aktywny datasets/arms/n5-plus-kj-mined-tens400.jsonl; źródło aktywne zachować.')

# Restrict checkpoint recommendations to completed pilots whose final model survives.
families=('cache/mlm-followup-20261111/mined/','cache/mlm-followup-20261111/u/','cache/mlm-followup-20261111/q0/',
          'cache/mlm-stage2-20261111/t1-a/','cache/mlm-stage2-20261111/t1-b/',
          'cache/mlm-teacher-pilots-20261111/p0-ensemble/','cache/mlm-teacher-pilots-20261111/p1-soup-v12/')
for c in detail['checkpoints']:
    if c['run_final_exists'] and any(x in c['path'] for x in families):
        add(c['path'],c['bytes'],'WSL: checkpointy zakończonych pilotów','Zachować cały final i wybrane biasy. Utrata wyłącznie możliwości wznowienia z tego kroku; final nadal nadaje się do oceny i nowego treningu. Nie trzeba powtarzać treningu, aby używać final.')
for f in wsl['large_files']:
    p=f['path']; parent=Path(p).parent
    if parent.name.startswith('bias-') and Path(p).name=='model.safetensors':
        selected=('/mlm-followup-20261111/u/bias-0.55/' in p or '/mlm-followup-20261111/mined/bias-0.55/' in p or '/mlm-followup-20261111/q0/bias-0.15/' in p or '/mlm-stage2-20261111/' in p and '/bias-0.15/' in p)
        if not selected and any(x in p for x in ('/mlm-followup-20261111/','/mlm-stage2-20261111/','/mlm-query-replan-20261112/')):
            add(str(parent),f['bytes'],'WSL: niewybrane eksporty biasu','Odtworzenie przez korektę biasu z zachowanego raw final, bez treningu; krótka operacja CPU/I/O. Zachować raw final, receptę i wyniki pomiarów.')
for t in translation:
    if t['all_fields_preserved']:
        add(t['source'],t['bytes'],'C: tłumaczenia zachowane w pliku zbiorczym','Wszystkie wiersze i pola zgodne w co najmniej jednym wierszu zbiorczym o tym samym id. Zachować '+t['target'])

totals=defaultdict(int)
for r in recommend:totals[r['group']]+=r['bytes']
text=['# Audyt miejsca — 13 listopada 2026','',
'Audyt odczytowy. Niczego nie usunięto, nie zatrzymano WSL ani kolejki. Poniższe ścieżki są rekomendacjami, nie skryptem wykonującym czyszczenie. Jednostka GiB = 2^30 bajtów. Rozmiary logiczne; kompresja NTFS, hardlinki i obraz WSL powodują, że odzysk na C: może być inny.', '',
'## Co zajmuje miejsce','',
'| Lokalizacja | Rozmiar |','|---|---:|',
f"| Repozytorium na C: bez zawartości symlinków WSL | {gib(repo['logical_bytes'])} GiB |",
f"| datasets w repozytorium | {gib(repo['directories']['datasets'])} GiB |",
f"| rzeczywiste runs na C: | {gib(repo['directories']['runs'])} GiB |",
f"| repozytorium tłumaczeń | {gib(inv['roots']['translation']['logical_bytes'])} GiB |",
'| Plik Ubuntu ext4.vhdx na Windows | 230.007 GiB |',
'| Zajęte wewnątrz systemu plików Ubuntu (df) | około 206 GiB |',
f"| Drzewo treningowe WSL, logiczne pliki unikalne w drzewie | {gib(wsl['logical_bytes'])} GiB |",
f"| Z tego bez plików mających hardlinki poza/przy drzewie | {gib(wsl['exclusive_logical_bytes'])} GiB |",'',
'Nie sumować obrazu WSL z jego podkatalogami. Globalne du pokazywało około 82 GiB dla treningu, osobne du około 91 GiB, ponieważ aktywna .venv współdzieli hardlinkami pakiety uv.', '',
'## Rekomendowane grupy','', '| Grupa | Suma logiczna |','|---|---:|']
for name,size in totals.items():text.append(f'| {name} | {gib(size)} GiB |')
text += ['', '## Dokładna lista do ręcznego usunięcia','',
'Ścieżki /mnt/c/... odpowiadają C:\\...; ścieżki /home/... są wewnątrz Ubuntu. Usuwać tylko wymienione podkatalogi checkpoint/bias/cache, nie całe nadrzędne katalogi eksperymentów. Lista JSON obok raportu zawiera te same ścieżki.']
for name in totals:
    text += ['', '### '+name,'']
    for r in recommend:
        if r['group']==name:text += [f"- `{r['path']}` — {gib(r['bytes'])} GiB. {r['reason']}"]
text += ['', '## Bezwzględnie zachować na potrzeby kolejki','',
'- S1: pełny checkpoint-1250, także optimizer.pt, scheduler.pt, RNG, scaler, stan kontrolera i próbka. Zalecam zachować również checkpoint-1200. Nie usuwać całego cache/mlm-followup-20261111/s1. Wykrycie folderu final nie oznacza, że S1 skończył: przerwany bieg też zapisał final.',
'- S1: s1-raw.jsonl, s1-scored.jsonl, s1-selection manifest i s1-scored.jsonl.teacher.json. Raw jest sprawdzany przy wznowieniu; końcowe scored to wejście treningu.',
'- p0-ensemble-80k.jsonl: nadzorca ponownie sprawdza sumę kontrolną, mimo zakończenia pilota P0.',
'- n5-plus-kj-mined-tens400.jsonl; base-plus-faqR-N.jsonl i base-plus-faqH-N.jsonl; obecne dane FAQ i ich manifesty.',
'- Surowy final A z continuation-ab/kl; surowe final T1-A/T1-B i bias-0.15. Eksporty biasów mają symlinki do plików final, więc final nie wolno usuwać.',
'- Wybrane U/mined bias-0.55, q0 bias-0.15 oraz wszystkie małe wyniki, logi, konfiguracje i manifesty. Pozostawiam je do powtarzania ocen.',
'- Bazowe źródła MLM KL/MNRL, squadv2-v2-all, fresh-unused-raw, P1 oraz models/soup-v12: bieżące lub przyszłe źródła odtwarzania. To nie są potwierdzone duplikaty. Nie usuwać całego datasets.',
'- Aktywna Linux .venv (~8.3 GiB). Windows .venv-lemma jest osobna i nieużywana przez obecną kolejkę.', '',
'## Tłumaczenia: czego NIE uznawać za duplikat','',
'Porównano wszystkie wiersze i wszystkie wartości pól dla wskazanych plików HotpotQA względem qa_merged_outputs oraz bazowego Clarin/rules względem translated-filters-partial. Wyniki: results/data/translation-subsets-20261113.json. Jest to sprawdzenie zachowania informacji, nie tylko liczby wierszy ani nazw plików.',
'HotpotQA: bad_answer_filter_evaluations.jsonl ma 11521 wierszy z id nieobecnym w zbiorczym, a wszystkie pozostałe 72674 wiersze mają różniące się pola. Nie usuwać go jako rzekomej kopii. Wiele osobnych etapów również zawiera brakujące rekordy lub inne oceny.',
'Clarin: training_with_translated_filters.jsonl to format query/pos/neg/scores, a nie pełny magazyn adnotacji. Oceny z maja są nowsze od tego eksportu. Nie rekomenduję usuwania kompletu translated.bad_answer_filter_evaluations*.jsonl na podstawie samego istnienia pliku training. Backupy nie zostały zbiorczo uznane za zbędne.', '',
'## Pozostałe duże obszary WSL','',
'- ~/.cache/huggingface ~17 GiB: modele wielu projektów, nie tylko SPLADE. Zachować modele nauczycieli i oryginalny sdadas/polish-splade. Nie proponuję usunięcia całego cache.',
'- ~/.cache/uv ~8.5 GiB: odtwarzalny cache instalatora, ale współdzielony hardlinkami z aktywnymi środowiskami; usunięcie nie daje automatycznie 8.5 GiB. Traktować jako dodatkową możliwość, nie wliczam do potwierdzonej listy.',
'- ~/.venvs ~13 GiB: pl-mmb-benchmark i pl-mmb-modern; inne projekty, nie usuwam ich bez potwierdzenia zakończenia tamtych prac.',
'- Inne drzewa projektów: multilang-kd ~18 GiB, scrapper ~17 GiB, bullshit-detector ~16 GiB, determine-brand ~11 GiB. Sam brak związku ze SPLADE nie oznacza, że są zbędne.',
'- Docker: niepodłączony wolumen postgres_company_brand_postgres_data ~4.006 GB to baza danych, nie cache. Nie zalecam prune --volumes. Obrazy zajmują tylko około 1 GB, build cache jest pusty.',
'- third_party/pirb/data ~14.5 GiB i pirb/cache ~3.4 GiB: zbiory i indeksy ocen; nie proponuję zbiorczego kasowania podczas przygotowania R/Q.', '',
'## Odzysk miejsca na Windows po sprzątaniu WSL','',
'WSL przechowuje pliki w dynamicznym ext4.vhdx. Usunięcie plików wewnątrz Ubuntu zwalnia przestrzeń dla Linux, ale nie gwarantuje natychmiastowego zmniejszenia obrazu na C:. Może być potrzebne osobne odzyskanie wolnych bloków/kompaktowanie po bezpiecznym zatrzymaniu prac; w tym audycie tego nie wykonano. Różnica 230 GiB obrazu i 206 GiB df nie jest gwarantowanym odzyskiem.',
'Dokumentacja Microsoft: https://learn.microsoft.com/en-us/windows/wsl/disk-space oraz https://devblogs.microsoft.com/commandline/windows-subsystem-for-linux-september-2023-update/.', '',
'## Koszt odtworzenia','',
'Niewybrane eksporty biasu: ponowna transformacja zachowanych wag, bez treningu. Cache filtrowania: ponowne filtrowanie zachowanego źródła. Teacher sparse/dense: ponowny scoring GPU, więc zachowujemy gotowy ensemble. Checkpointy pilotów: final zostaje i wystarcza do oceny/nowych treningów; dokładnego stanu optymalizatora z usuniętego kroku nie odzyskamy bez ponowienia treningu. Nie twierdzę, że wszystkie dawne treningi są szybkie do odtworzenia.', '']
(EXP/'results/summary_disk_cleanup_20261113.md').write_text('\n'.join(text),encoding='utf-8')
(EXP/'results/data/disk-cleanup-candidates-20261113.json').write_text(json.dumps({'recommendations':recommend,'totals_by_group_bytes':dict(totals)},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'groups_gib':{k:gib(v) for k,v in totals.items()},'entries':len(recommend)},ensure_ascii=False))
