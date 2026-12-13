"""Run the requested pause as a durable CPU-only metadata watcher."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, PYTHON

unit = Path.home() / '.config/systemd/user/splade-rq-pause.service'
unit.write_text('\n'.join(['[Unit]', 'Description=Verify and preserve S1 quarter before priority RQ',
    '[Service]', 'Type=simple', f'WorkingDirectory={ROOT}',
    f'ExecStart={PYTHON} {Path(__file__).with_name("pause_5070_s1_for_rq.py")}',
    'Environment=PYTHONUNBUFFERED=1', 'Environment=OMP_NUM_THREADS=2',
    'Environment=PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
    f'StandardOutput=append:{ROOT}/logs/splade-rq-pause.log',
    f'StandardError=append:{ROOT}/logs/splade-rq-pause.log',
    '[Install]', 'WantedBy=default.target', '']))
subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
subprocess.run(['systemctl', '--user', 'enable', '--now', 'splade-rq-pause.service'], check=True)
print('S1 checkpoint audit and post-measurement pause watcher started.', flush=True)
