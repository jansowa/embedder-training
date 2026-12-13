"""Prevent incomplete release-card averages and preserve diagnostic comparisons."""
import importlib.util
from pathlib import Path

import pytest

QUEUES = Path(__file__).resolve().parents[1] / 'experiments/polish-splade-2026-10/queues'


def module(name):
    spec = importlib.util.spec_from_file_location(name, QUEUES / (name + '.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_incomplete_public_results_never_produce_full_mean():
    queue = module('queue_5070_release_reference')
    result = queue.aggregate({'task-a': 90.}, ['task-a', 'task-b'])
    assert result['mean_ndcg@10'] is None
    assert result['partial_mean_ndcg@10'] == 90.
    assert not result['complete']
    completed = queue.aggregate({'task-a':90., 'task-b':10.}, ['task-a','task-b'])
    assert completed['mean_ndcg@10'] == 50.
    assert completed['complete']


def test_raw_results_reject_missing_tasks_and_nan():
    queue = module('queue_5070_release_reference')
    with pytest.raises(ValueError, match='Missing tasks'):
        queue.extract_scores({'results':[{'a':{'NDCG@10':70.}}]}, ['a','b'])
    with pytest.raises(ValueError, match='Invalid'):
        queue.extract_scores({'results':[{'a':{'NDCG@10':float('nan')}}]}, ['a'])
    assert queue.extract_scores({'results':[{'a':{'NDCG@10':70.}}]}, ['a']) == {'a':70.}
    assert queue.extract_scores({'results':[{'a':70.,'datasets':1,'average_ndcg@10':70.}]}, ['a']) == {'a':70.}


def test_release_priority_releases_control_between_jobs(tmp_path, monkeypatch):
    queue = module('queue_5070_release_reference')
    marker = tmp_path / 'priority.json'
    marker.write_text('{}')
    monkeypatch.setattr(queue, 'PRIORITY', marker)
    monkeypatch.setattr(queue, 'status', lambda *args, **kwargs: None)
    with pytest.raises(SystemExit) as error:
        queue.wait_priority()
    assert error.value.code == 0


def test_diagnostic_q0_is_compared_to_t1a_not_native():
    diagnostic = module('diagnose_5070_expansion')
    def metrics(dims, weight):
        return {'mean_quantized_active_dims':dims, 'expansion_weight_fraction':weight,
                'expansion_dimension_fraction':weight}
    models = {}
    for name,dims,weight in [('T1-A',30.,.50),('T1-A-q0',40.,.60),('A',35.,.55),('native-polish-splade',87.,.81)]:
        models[name]={'measurements':{'queries':{form:metrics(dims,weight) for form in ('raw','deployment')}}}
    rows = diagnostic.query_deltas({'models':models})
    assert len(rows) == 2
    assert rows[0]['reference'] == 'T1-A'
    assert rows[0]['query_dims_delta'] == 10.
    assert rows[0]['expansion_weight_delta_pp'] == pytest.approx(10.)


def test_priority_does_not_terminate_current_task(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    queue = module('queue_5070_release_reference')
    (tmp_path/'logs').mkdir()
    marker = tmp_path/'priority.json'
    marker.write_text('{}')
    class Child:
        pid = 123
        returncode = 0
        polls = 0
        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0
    monkeypatch.setattr(queue,'ROOT',tmp_path)
    monkeypatch.setattr(queue,'PRIORITY',marker)
    monkeypatch.setattr(queue.subprocess,'Popen',lambda *a,**kw:Child())
    monkeypatch.setattr(shutil,'disk_usage',lambda p:SimpleNamespace(free=100_000_000_000))
    monkeypatch.setattr(queue.time,'sleep',lambda n:None)
    monkeypatch.setattr(queue.os,'killpg',lambda *a:pytest.fail('Priority must not kill a running task'))
    statuses=[]
    monkeypatch.setattr(queue,'status',lambda name,**kw:statuses.append(name))
    assert queue.run(['fake'],'task',{})
    assert statuses == ['finishing_task_before_release']
