"""Install a CPU-only boundary watcher; preparation is separate from GPU work."""
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT, PYTHON


def main():
    units = Path.home() / '.config/systemd/user'
    for name, script in [('splade-d-s1', 'queue_5070_d_s1.py'), ('splade-d-boundary', 'activate_5070_d_plan.py')]:
        content = '\n'.join([
            '[Unit]', 'Description=SPLADE planner D diagnostic and S1 boundary',
            '[Service]', 'Type=simple', f'WorkingDirectory={ROOT}',
            f'ExecStart={PYTHON} {Path(__file__).with_name(script)}',
            'Environment=WANDB_MODE=disabled', 'Environment=PYTHONUNBUFFERED=1',
            'Environment=PATH=/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
            'Environment=ORPHAN_GUARD_EXEMPT=1', 'KillMode=control-group',
            'Restart=on-failure', 'RestartSec=30', 'TimeoutStopSec=60',
            f'StandardOutput=append:{ROOT}/logs/{name}.log',
            f'StandardError=append:{ROOT}/logs/{name}.log',
            '[Install]', 'WantedBy=default.target', ''])
        (units / f'{name}.service').write_text(content)
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', '--user', 'enable', '--now', 'splade-d-boundary.service'], check=True)
    print('Boundary installed: waits for full mined result; GPU pilot unchanged.', flush=True)


if __name__ == '__main__':
    main()
