"""Stop only fact20 processes at the user's explicit request; retain artifacts."""
import json
import os
from pathlib import Path
import signal
import time
from datetime import datetime
from zoneinfo import ZoneInfo

R=Path('/mnt/c/work/embedder-training-v2')
state_path=R/'logs/fact20-20261128-state.json'
previous=json.loads(state_path.read_text())
targets=[]
for path in Path('/proc').iterdir():
    if not path.name.isdigit():continue
    try:args=(path/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    if any(a.endswith(b'/queue_5070_fact20.py') or a.endswith(b'/run_pirb_fact20.py') or a.endswith(b'/fact20_loader_smoke.py') for a in args):
        targets.append((int(path.name),[os.fsdecode(a) for a in args if a]))
for pid,args in sorted(targets,key=lambda t:not any(a.endswith('/queue_5070_fact20.py') for a in t[1])):
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
time.sleep(2)
remaining=[]
for pid,args in targets:
    try:
        status=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]
        if status!='Z':
            os.kill(pid,signal.SIGKILL)
            remaining.append(pid)
    except (FileNotFoundError,ProcessLookupError):pass
time.sleep(1)
for pid,_ in targets:
    p=Path(f'/proc/{pid}/stat')
    assert not p.exists() or p.read_text().split(') ',1)[1].split()[0]=='Z', f'Process remains: {pid}'
result=dict(status='paused',time=datetime.now(ZoneInfo('Europe/Warsaw')).isoformat(timespec='seconds'),
            reason='User requested project stop to release resources',previous_state=previous,
            stopped_processes=targets,forced_after_sigterm=remaining,artifacts_preserved=True)
state_path.write_text(json.dumps(result,indent=2)+'\n')
(R/'logs/fact20-stop-20261201.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
