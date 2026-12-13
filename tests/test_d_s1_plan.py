import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'experiments/polish-splade-2026-10/queues'))
from prepare_5070_d_s1 import recover_sample
from queue_5070_d_s1 import mined_decision
from training.splade_regularizer_control import document_sample


def test_historical_sample_streaming_matches_training_with_multiple_positives_and_duplicates(tmp_path):
    rows = [{'pos': ['a', 'b'], 'neg': ['b', 'c', 'd']},
            {'pos': ['c'], 'neg': ['e', 'f', 'a']},
            {'pos': ['a'], 'neg': ['f', 'g', 'h']}]
    source = tmp_path / 'rows.jsonl'
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    expanded = []
    for row in rows:
        for positive in row['pos']:
            expanded.append(dict(positive=positive, **{f'negative_{i}': value for i, value in enumerate(row['neg'])}))
    for size in (3, 4, 256):
        recovered, count = recover_sample(source, size)
        assert recovered == document_sample(expanded, size)
        assert count == 8


def arm(tiny, held, density=419, postings=6000):
    return {'tiny10': {'score': tiny}, 'heldout8': {'score': held},
            'selected': {'density': {'mean': density}}, 'cost': {'metrics': {'postings_per_query': postings}}}


@pytest.mark.parametrize('tiny,held,postings,adopt', [
    (60.2, 41.2, 6000, True), (60.3, 41.19, 6000, False),
    (60.19, 41.3, 6000, False), (60.3, 41.3, 17000, False)])
def test_evening_mined_rule_requires_both_gains_and_budget(tiny, held, postings, adopt):
    result = mined_decision(arm(60, 41), arm(tiny, held, postings=postings), arm(60, 41), [])
    assert result['use_mined_lists'] is adopt
