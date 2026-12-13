import importlib.util
from pathlib import Path

path=Path(__file__).resolve().parents[1]/'experiments/polish-splade-2026-10/queues/reranker_night_policy.py'
spec=importlib.util.spec_from_file_location('reranker_night_policy',path)
policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)


def arm(tiny,heldout):return {'tiny10':{'score':tiny},'heldout8':{'score':heldout}}


def test_heldout_precedes_opposing_tiny_signal():
    assert policy.normalization_choice(arm(63,42),arm(63,43.5),arm(64,43),arm(64,43))['normalization']=='global'
    assert policy.normalization_choice(arm(63,42),arm(65,42.5),arm(64,43),arm(64,43))['normalization']=='minmax61'


def test_inconclusive_global_control_uses_c0_evidence():
    assert policy.normalization_choice(arm(63,42.5),arm(64.05,43.05),arm(64,43),arm(64,43))['normalization']=='global'
    assert policy.normalization_choice(arm(64,43),arm(64.05,43.05),arm(64,43),arm(64,43))['normalization']=='minmax61'


def test_emergency_disk_guard_preserves_artifacts_without_relaunch(tmp_path,monkeypatch):
    import sys
    import shutil
    from types import SimpleNamespace
    import pytest
    monkeypatch.syspath_prepend(str(path.parent))
    import queue_5070_c0_r2 as controls
    (tmp_path/'logs').mkdir()
    calls=[];killed=[]
    child=SimpleNamespace(pid=1234,poll=lambda:None,wait=lambda:0)
    monkeypatch.setattr(controls,'ROOT',tmp_path)
    monkeypatch.setattr(controls,'require_space',lambda *args:None)
    monkeypatch.setattr(controls,'status',lambda *args,**kwargs:None)
    monkeypatch.setattr(controls.subprocess,'Popen',lambda *args,**kwargs:(calls.append(args) or child))
    monkeypatch.setattr(controls.os,'killpg',lambda *args:killed.append(args))
    monkeypatch.setattr(shutil,'disk_usage',lambda *args:SimpleNamespace(free=1))
    with pytest.raises(RuntimeError,match='emergency disk reserve'):
        controls.command(['fake-worker'],'test',{})
    assert len(calls)==len(killed)==1
