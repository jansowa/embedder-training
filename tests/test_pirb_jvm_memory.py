import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/run_pirb.py'
    spec=importlib.util.spec_from_file_location('pirb_memory_test',path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def test_heap_is_bounded_once_without_starting_jvm(monkeypatch):
    calls=[]
    monkeypatch.delenv('PIRB_JAVA_MAX_HEAP',raising=False)
    monkeypatch.setitem(sys.modules,'jnius_config',SimpleNamespace(vm_running=False,add_options=lambda x:calls.append(x)))
    m=module();m.configure_jvm_memory();m.configure_jvm_memory()
    assert calls==['-Xmx4g']


def test_bad_heap_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules,'jnius_config',SimpleNamespace(vm_running=False))
    monkeypatch.setenv('PIRB_JAVA_MAX_HEAP','4g -other-flag')
    with pytest.raises(ValueError):module().configure_jvm_memory()


def test_late_configuration_is_not_silently_ignored(monkeypatch):
    monkeypatch.delenv('PIRB_JAVA_MAX_HEAP',raising=False)
    monkeypatch.setitem(sys.modules,'jnius_config',SimpleNamespace(vm_running=True))
    with pytest.raises(RuntimeError,match='before importing'):module().configure_jvm_memory()
