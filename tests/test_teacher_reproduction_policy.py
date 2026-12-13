import importlib.util
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[1]/'logs/staged_teacher_reproduction_policy.py'
spec=importlib.util.spec_from_file_location('teacher_policy',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def sample():
    import numpy as np
    rows=[{'pos':['p'],'neg':['a','b']} for _ in range(128)]
    values=np.random.default_rng(42).uniform(1,40,384);values[0:3]=[1.,2.,3.]
    return rows,values


def test_local_numeric_deviation_requires_authorization():
    rows,expected=sample();actual=expected.copy();actual[2]+=.12
    assert not m.teacher_agreement(rows,expected,actual)['passed']
    result=m.teacher_agreement(rows,expected,actual,allow_numeric_noise=True)
    assert result['passed'] and not result['strict_passed'] and result['accepted_numerical_noise']
    assert result['failed_strict_pairs']==1


@pytest.mark.parametrize('kind',['scale','shift','wrong_pairs'])
def test_systematic_drift_remains_blocked(kind):
    rows,expected=sample()
    actual={'scale':expected*1.05,'shift':expected+.3,'wrong_pairs':expected[::-1]}[kind]
    assert not m.teacher_agreement(rows,expected,actual,allow_numeric_noise=True)['passed']
