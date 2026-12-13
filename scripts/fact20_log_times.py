import re
from pathlib import Path
R=Path('/mnt/c/work/embedder-training-v2')
for name in ['reranker-20261114-release-full-nq-pl.log','reranker-20261114-release-full-dbpedia-pl.log']:
 s=(R/'logs'/name).read_text()
 print(name)
 for part in re.split(r'(?=\[PIRB\] Evaluation JVM)',s):
  if not part.strip():continue
  ts=re.findall(r'2026-11-\d\d \d\d:\d\d:\d\d',part)
  progress=re.findall(r'Reading passages:[^\r\n]+',part)
  print(ts[:1],ts[-1:],progress[-1:])
print('disk',__import__('shutil').disk_usage('/mnt/c'))
