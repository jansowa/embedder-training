import importlib
import json
from pathlib import Path
import struct

import pytest


@pytest.fixture
def queue(monkeypatch):
    folder=Path(__file__).resolve().parents[1]/'experiments/polish-splade-2026-10/queues'
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module('benchmark_static_k6_20261121')


def test_pause_at_complete_checkpoint(queue,tmp_path,monkeypatch):
    checkpoint=tmp_path/'checkpoint-2000';checkpoint.mkdir()
    for name in ['optimizer.pt','scheduler.pt','rng_state.pth']:(checkpoint/name).write_bytes(b'state')
    (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step':2000}))
    (checkpoint/'model.safetensors').write_bytes(struct.pack('<Q',2)+b'{}')
    state=tmp_path/'queue.json'
    state.write_text(json.dumps(dict(status='running',action='124m-train-dose3',worker_pid=11,pid=10)))
    monkeypatch.setattr(queue,'CHECKPOINT',checkpoint)
    monkeypatch.setattr(queue,'QUEUE_STATE',state)
    monkeypatch.setattr(queue,'status',lambda *a,**k:None)
    actions=[]
    monkeypatch.setattr(queue.os,'kill',lambda *a:actions.append(a))
    monkeypatch.setattr(queue,'systemctl',lambda *a:actions.append(a))
    assert queue.pause()['global_step']==2000
    assert actions==[(11,queue.signal.SIGSTOP),(10,queue.signal.SIGSTOP),('disable',queue.SERVICE),('stop',queue.SERVICE)]


def test_cleanup_is_confined(queue,tmp_path,monkeypatch):
    base=tmp_path/'owned';base.mkdir()
    monkeypatch.setattr(queue,'BASE',base)
    outside=tmp_path/'other';(outside/'cache').mkdir(parents=True)
    with pytest.raises(AssertionError):queue.cleanup(outside)
    assert (outside/'cache').exists()
    inside=base/'task';(inside/'cache').mkdir(parents=True)
    queue.cleanup(inside)
    assert not (inside/'cache').exists()


def test_mean_requires_all_tasks(queue,tmp_path,monkeypatch):
    package=tmp_path/'package';package.mkdir()
    lines=['| set | t'+str(i)+' | 40 | 3060 | 41 | 42 | 43 | 1 | 2 | 3 | 50 |' for i in range(25)]
    (package/'summary_tb.md').write_text('\n'.join(lines))
    monkeypatch.setattr(queue,'PACKAGE',package)
    monkeypatch.setattr(queue,'ROOT',tmp_path)
    monkeypatch.setattr(queue,'REPORT',tmp_path/'report.md')
    monkeypatch.setattr(queue,'RESULT',tmp_path/'result.json')
    monkeypatch.setattr(queue.subprocess,'run',lambda *a,**k:type('Result',(),{'returncode':0})())
    result={'scores':{}}
    queue.report(result)
    assert 'mean32' not in result
    result['scores']={task:60 for task in queue.SPECIAL}
    queue.report(result)
    assert result['mean32']==pytest.approx((25*43+7*60)/32)
