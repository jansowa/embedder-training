import hashlib,json,subprocess
from pathlib import Path
R=Path('/mnt/c/work/embedder-training-v2')
P=R/'datasets/transfer/transfer-5070-20261128-fact20/models'
models={
'D':(P/'arm-dense-kl-n5kj-mined-dose3-ens400-r2v12-bias015','eaeb87e0b1a85d8ab55c245b466f48380efaa5f80f158fcf4f2975ffdd1c7574'),
'F':(P/'arm-dense-kl-n5kj-mined-dose3-fact20-ens400-r2v12-bias014','7541f39cee9a12e2e24b520f1036c27184eb72da4259551c9662bed1180d5e4e'),
'Q':(P/'soup-v20-dq-bias015','6f4f9973f6608f95aae5e7ad1afc887ca02cb554182fab42ce3623c5398f01d5'),
'QF':(R/'datasets/transfer/unpacked-5070-20261114/release-20261113/full/soup-v20-dqf-bias015','f54097ea44e47c0d56e060b9b48fa96f789b419a5012996d7602c22ae5ee3e4e')}
for label,(p,expected) in models.items():
 digest=hashlib.sha256()
 with p.joinpath('model.safetensors').open('rb') as weights:
  for block in iter(lambda: weights.read(8*1024*1024), b''):
   digest.update(block)
 h=digest.hexdigest()
 print(label,h,flush=True)
 assert h==expected,(label,h)
out=R/'results/fact20_in_domain_5070.md'
base=R/'cache/release-package-20261114'
groups={'nq-pl':['nq-pl'],'hotpotqa-pl':['hotpotqa-pl'],'poleval-2022-wiki-trivia':['poleval-2022-dev-0-wiki-trivia','poleval-2022-test-A-wiki-trivia','poleval-2022-test-B-wiki-trivia'],'dbpedia-pl':['dbpedia-pl']}
lines=['# fact20 — PIRB 5070','', 'Stan 2026-11-28: kontrola wstępna; ewaluacji nie uruchomiono z powodu ograniczonego miejsca na fizycznym dysku C:. Brak nowych wyników.','',
'C: 39 935 242 240 bajtów wolnego (37,19 GiB); D: 7 384 227 840 bajtów (6,88 GiB). Odczyt Win32_LogicalDisk. WSL leży na C:. Wartość 760 GiB z df opisuje przestrzeń wirtualnego systemu plików, nie zapas fizycznego hosta.','',
'`readlink -f` i `df -h`:', '', '```text',
'cache/ -> /home/jsowa/work/embedder-training-5070/cache',
'models/ -> /home/jsowa/work/embedder-training-5070/models',
'third_party/pirb/cache -> /home/jsowa/work/embedder-training-5070/third_party/pirb/cache',
'/dev/sdd: 1007G size, 196G used, 760G avail, 21% used (wartości wirtualne)',
'runs/ -> /mnt/c/work/embedder-training-v2/runs',
'C: 534G size, 496G used, 39G avail, 93% used', '```','',
'Historyczny audyt `experiments/polish-splade-2026-10/results/data/release-paired-cleanup-20261117.json` podaje dla cache NQ 76 089 552 478 bajtów (70,87 GiB). To historyczny cache, a nie dokładna prognoza nowego indeksu. Bez sprawdzonego górnego oszacowania nie uruchomiono NQ przy 37,19 GiB zapasu. Wiki-trivia według zlecenia wymaga około 50 GB na model. Niczego poza ewentualnie wskazanym archiwum nie usunięto. Archiwum zachowano.','',
'Archiwum SHA256: `d6e4355360f29f0f47859115acd1fa2a7c1806694af04d06dd78e573ac1c400c`; rozpakowane do `datasets/transfer/transfer-5070-20261128-fact20/`. Wszystkie 28 pozycji `sha256sum -c SHA256SUMS`: OK. Osobno porównano cztery sumy wag z wartościami ze zlecenia: OK.','',
'| Zadanie | D | F | F − D | Q | QF historyczny | QF − Q |','|---|---:|---:|---:|---:|---:|---:|']
for group,tasks in groups.items():
 for task in tasks:
  raw=base/group/f'full-results-{task}.json'
  score=json.loads(raw.read_text())['results'][0][task]
  lines.append(f'| {task} | — | — | — | — | {score:.2f} | — |')
lines+=['','QF powyżej pochodzi z zachowanych przebiegów 17–18.11, nie jest nowym pomiarem. Nie zatwierdzono jeszcze jego użycia w porównaniu.','',
'Porównano zbiorczy `experiments/polish-splade-2026-10/results/data/release-package-20261114.json` (regime=quantized, SHA QF), surowe JSON-y poniżej oraz konfiguracje full-models.json/full-paired-models.json w tych samych katalogach: fp16=true, quantize_queries=true, max_seq_length=512, batch_size=8, threads=6. Historyczne JSON-y nie zawierają commitu PIRB. Obecny commit pochodzi z 05.11, ale sama data nie dowodzi stanu kodu użytego 18.11. Jeśli nie uda się tego potwierdzić, QF należy policzyć razem z D/F/Q.','',
'Czasy historyczne (czas ścienny, bez pomiarów wydajności CPU):','',
'- HotpotQA: log `logs/release-paired-full-hotpotqa-pl.log`, 17.11 22:14:43 → 18.11 01:29:32 plus 5 min 38 s wyszukiwania: około 3,34 h/model; etap D/F/Q około 10,0 h, z ponownym QF około 13,4 h.',
'- Wiki-trivia: logi `logs/release-paired-full-poleval-2022-*-wiki-trivia.log`, 18.11 01:41:38 → 06:19:41 plus wyszukiwanie trzech splitów: około 4,68 h/model; etap D/F/Q około 14,0 h, z QF około 18,7 h. Wspólny indeks na trzy splity.',
'- NQ: log `logs/reranker-20261114-release-full-nq-pl.log` zawiera kilka przerwanych/wznawianych startów 16–17.11. Ostatni fragment 17.11 15:24:12 → 16:21:51 plus 1 min wyszukiwania to tylko około 0,98 h i nie obejmuje pełnego kodowania. Nie stanowi poprawnej podstawy pełnego szacunku etapu; szacunek wymaga uzupełnienia przed startem.',
'- DBpedia: log `logs/release-paired-full-dbpedia-pl.log`, 17.11 21:10:29 → 22:13:15 plus 13 s wyszukiwania, około 1,05 h, ale użyto wcześniej zakodowanych dokumentów. Wcześniejszy `logs/reranker-20261114-release-full-dbpedia-pl.log` kończy się po nieudanym indeksowaniu. Pełny szacunek etapu wymaga uzupełnienia przed startem.','',
'Wymiary/doc, wymiary/query i postings/query: brak tych pól w historycznych surowych JSON-ach QF; brak nowych przebiegów D/F/Q. Nie podstawiano gęstości z 3060. Czasy nowych przebiegów: brak.','',
'Modele (ścieżka i SHA256 model.safetensors):','']
for label,(p,h) in models.items():lines.append(f'- {label}: `{p.relative_to(R)}` — `{h}`')
lines+=['','Surowe JSON-y historycznego QF:','']
for group,tasks in groups.items():
 for task in tasks:lines.append(f'- `cache/release-package-20261114/{group}/full-results-{task}.json`')
lines+=['','Stan kodu w kontroli wstępnej:','',f"- Repo: `{subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip()}` (lokalne zmiany istnieją).",f"- third_party/pirb: `{subprocess.check_output(['git','-C',str(R/'third_party/pirb'),'rev-parse','HEAD'],text=True).strip()}`; lokalna zmiana backend/sparse.py."]
out.parent.mkdir(exist_ok=True);out.write_text('\n'.join(lines)+'\n')
print(out)
