from pathlib import Path
import sys
import math

import pytest

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT/'experiments/polish-splade-2026-10/queues'))
from rq_policy_5070 import minmax,ensemble,positive_probability,r0_decision
from rq_rerank_5070 import metric


def test_teacher_normalization_precedes_averaging_and_is_query_local():
    assert ensemble([[10,20,30],[1000,0,500]])==pytest.approx([.5,.25,.75])
    assert minmax([7,7])==[0,0]
    with pytest.raises(ValueError):minmax([1,float('nan')])


@pytest.mark.parametrize('gain,adopt',[(.999,False),(1.,True),(1.01,True)])
def test_r0_gate_uses_ensembles_and_current_proxy(gain,adopt):
    decision=r0_decision({'current_proxy':70.,'rerankers':70.+gain,'all':69.,'rr0':90.})
    assert decision['run_R1'] is adopt


def test_teacher_only_temperature_scaling_preserves_student_temperature():
    scores=[.9,.6,.1]
    chosen_T=.23
    assert positive_probability(scores,chosen_T)==pytest.approx(positive_probability([v*2/chosen_T for v in scores],2.))


def test_r0_metric_accounts_for_missing_relevant_documents_and_graded_labels():
    q={'ids':['wrong','a','b'],'relevant':['a','b','missing'],'relevant_scores':[2,1,3]}
    from sklearn.metrics import ndcg_score
    actual=metric(q,[.2,.9,.1])
    expected=ndcg_score([[2,1,3,0,0,0,0,0,0,0]],[[.8,.000001,0,.100001,0,0,0,0,0,0]],k=10)*100
    assert actual==pytest.approx(expected)


def test_rq_configs_keep_t1b_recipe():
    import yaml
    base=yaml.safe_load((ROOT/'experiments/polish-splade-2026-10/configs/next/5070/mlm-stage2-20261111-t1-b.yaml').read_text())
    for tag in ('rr','faqR','faqH'):
        path=ROOT/f'experiments/polish-splade-2026-10/configs/next/5070/rq-20261113-{tag}.yaml'
        if not path.exists():pytest.skip('Prepared on experiment machine')
        config=yaml.safe_load(path.read_text())
        for value in (base,config):
            value.pop('runs_dir',None);value.pop('train_data',None)
        assert config==base


def test_approved_faq_selection_has_equal_dose_length_and_domain_limits():
    import json
    path=ROOT/'experiments/polish-splade-2026-10/results/data/faq-selection-20261113.json'
    if not path.exists():pytest.skip('Selection prepared on experiment machine')
    value=json.loads(path.read_text())
    assert value['coverage_matched'] is False
    assert value['skip_faqR_20000'] is True
    assert value['control']['rows']==value['hard']['rows']==value['target_rows']
    assert value['target_rows']>=5000
    assert value['overlap_control_hard_ids']==0
    for k in range(5):
        assert abs(value['control']['ratio_bins'].get(str(k),0)-value['hard']['ratio_bins'].get(str(k),0))<=.02+1e-9
    assert max(value['hard']['domains'].values())<=.03+1e-9
    assert max(value['control']['domains'].values())<=.03+1e-9
