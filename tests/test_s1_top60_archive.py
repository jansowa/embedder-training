import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

KITCHEN = Path('/mnt/c/work/data-kitchen/retrieval-data-kitchen-stage2-20261111/bridge')


def test_full_top60_archive_stays_aligned_when_group_mining_changes_row_order(tmp_path, monkeypatch):
    path = KITCHEN / 'mine_s1_top60_5070.py'
    if not path.exists():
        pytest.skip('Kitchen adapter installed on experiment machine')
    sys.path.insert(0, str(KITCHEN))
    spec = importlib.util.spec_from_file_location('s1_top60_archive_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / 'rows.jsonl'
    rows = [{'query_id': str(i), 'query': f'q{i}', 'p1_source': group,
             'pos': ['positive'], 'neg': [f'old{j}' for j in range(10)]}
            for i, group in enumerate(['msmarco', 'squadv2', 'msmarco'])]
    module.write_rows(source, rows)
    monkeypatch.setattr(module.miner, 'select_negatives', lambda candidates, *a, **kw: (candidates[:10], [], {}))
    def fake_mine(args):
        selected = list(module.rows(args.rows))
        rendered = []
        for group in dict.fromkeys(row['p1_source'] for row in selected):
            for row in selected:
                if row['p1_source'] != group:
                    continue
                candidates = [f"{row['query']}-candidate-{j}" for j in range(60)]
                negatives, _, _ = module.miner.select_negatives(candidates, row['pos'], row['neg'])
                rendered.append(dict(row, neg=negatives))
        module.write_rows(args.output, rendered)
    monkeypatch.setattr(module.miner, 'main', fake_mine)
    pilot = tmp_path / 'datasets/arms/mlm-followup-20261111'
    pilot.mkdir(parents=True)
    for name, timestamp in [('mined-80k-raw.jsonl.mined.json', 1000), ('mined-80k-scored.jsonl.teacher.json', 10000)]:
        p = pilot / name
        p.write_text('{}')
        os.utime(p, (timestamp, timestamp))
    monkeypatch.setattr(module, 'add_teacher_scores', lambda archive, root, estimate: {'scored': False})
    output = tmp_path / 'mined.jsonl'
    module.main(SimpleNamespace(root=tmp_path, rows=source, student=tmp_path, output=output,
                               cache=tmp_path / 'cache', fresh_only=None))
    archived = list(module.archive_rows(tmp_path / 'cache/top60.jsonl.gz'))
    assert [row['query_id'] for row in archived] == ['0', '2', '1']
    assert all(len(row['candidates']) == 60 for row in archived)
    assert all(row['candidates'][0].startswith(row['query']) for row in archived)
    result = list(module.rows(output))
    assert [row['query_id'] for row in result] == ['0', '1', '2']
    assert all(row['neg'][0].startswith(row['query']) for row in result)


def test_teacher_budget_can_skip_scoring_without_importing_gpu_libraries():
    path = KITCHEN / 'mine_s1_top60_5070.py'
    if not path.exists():
        pytest.skip('Kitchen adapter installed on experiment machine')
    sys.path.insert(0, str(KITCHEN))
    spec = importlib.util.spec_from_file_location('s1_top60_budget_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module.add_teacher_scores(Path('not-read'), Path('.'), 1801)['scored']
