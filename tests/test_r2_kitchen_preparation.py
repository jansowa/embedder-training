"""Optional integration with sibling kitchen, synthetic rows only, never mining/GPU."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import pytest

BRIDGE=Path(__file__).resolve().parents[2]/'data-kitchen/retrieval-data-kitchen-stage2-20261111/bridge'
pytestmark=pytest.mark.skipif(not BRIDGE.exists(),reason='Sibling data kitchen is optional')

def load(name):
    sys.path.insert(0,str(BRIDGE))
    spec=importlib.util.spec_from_file_location(name,BRIDGE/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

def archive_row(index=0):
    pos='P'*40
    candidates=[{'rank':i,'text':f'{i:04d}'+'n'*36,'teacher_scores':[3-i/100,2-i/100,1-i/100]} for i in range(1,61)]
    candidates[0]['text']=pos
    return {'row_index':index,'query_id':str(index),'query':f'q{index}','pos':[pos],
        'known_positives':[pos,candidates[1]['text']],
        'positive_teacher_scores':[[6.,5.,4.]],'candidates':candidates}

def test_strict_rank_bands_and_false_negative_exclusion():
    module=load('prepare_r2_top60_5070');row=archive_row()
    a=module.sample_epoch(row,0);b=module.sample_epoch(row,1)
    assert len(a)==len(b)==10
    assert sum(c['rank']<=30 for c in a)==5
    assert sum(c['rank']>30 for c in a)==5
    assert not set(c['text'] for c in a)&set(row['known_positives'])
    assert a==module.sample_epoch(row,0)
    assert a!=b
    row['candidates']=row['candidates'][:20]
    with pytest.raises(ValueError,match='Insufficient'):module.sample_epoch(row,0)


def test_approved_length_fallback_borrows_before_using_outside_window():
    module=load('prepare_r2_top60_5070');row=archive_row()
    row['candidates']=row['candidates'][:35]
    row['candidates'][31]['text']='x'
    chosen,stats=module.sample_epoch(row,0,allow_fallback=True,return_stats=True)
    assert len(chosen)==10 and stats=={'borrowed_other_band':1,'outside_window':0}
    assert sum(c['rank']<=30 for c in chosen)==6
    row['candidates']=row['candidates'][:14]
    for c in row['candidates'][8:]:c['text']='x'*c['rank']
    a,stats=module.sample_epoch(row,0,allow_fallback=True,return_stats=True)
    assert len(a)==10 and stats['outside_window']==4
    assert [c['rank'] for c in a if len(c['text'])<20]==[9,10,11,12]
    assert (a,stats)==module.sample_epoch(row,0,allow_fallback=True,return_stats=True)


def test_teacher_audit_scores_missing_old_negative_without_changing_candidates(tmp_path,monkeypatch):
    import types
    import torch
    scorer=load('score_r2_top60_5070')
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setitem(sys.modules,'splade_teacher_scores',types.SimpleNamespace(splade_score_fn=lambda *a,**k:lambda q,p:[3.]*len(p)))
    monkeypatch.setitem(sys.modules,'dense_teacher_scores',types.SimpleNamespace(dense_score_fn=lambda *a,**k:lambda q,p:[1.]*len(p)))
    directory=tmp_path/'datasets/arms';directory.mkdir(parents=True)
    (directory/'n5-plus-kj-mined-tens400.jsonl').write_text(json.dumps(dict(query='q',pos=['positive'],neg=['old missing'],pos_scores=[2.],neg_scores=[2.]))+'\n')
    output=tmp_path/'scores';output.mkdir()
    archive=tmp_path/'top60.gz'
    def write(path,row):
        with gzip.open(path,'wt') as f:f.write(json.dumps(row)+'\n')
    raw=dict(row_index=0,candidates=[{'text':'new candidate'}])
    write(archive,raw)
    for name in ['sparse','dense']:write(output/(name+'-scores.jsonl.gz'),dict(row_index=0,positive=[2.],candidates=[2.]))
    before=archive.read_bytes()
    scorer.verify_all_original_scores(tmp_path,archive,output,1.,tmp_path/'soup',expected_rows=1)
    result=json.loads((output/'current-teacher-reproduction-full.json').read_text())
    assert result['passed'] and result['pairs']==2 and result['max_absolute_error']==0
    assert result['old_negatives_scored_separately_for_audit']==1
    assert archive.read_bytes()==before

@pytest.mark.parametrize('normalization',['global','minmax61'])
def test_small_scored_archive_builds_two_calibrated_epoch_blocks(tmp_path,monkeypatch,normalization):
    import numpy as np
    from scipy.special import softmax
    module=load('build_r2_epoch_blocks_5070')
    directory=tmp_path/'datasets/arms';directory.mkdir(parents=True)
    source=directory/'n5-plus-kj-mined-tens400.jsonl'
    base=[dict(query_id=str(i),query=f'q{i}',pos=['P'*40],neg=[f'old{j}' for j in range(10)],
               pos_scores=[4.],neg_scores=[0.]*10) for i in range(2)]
    source.write_text('\n'.join(json.dumps(r) for r in base)+'\n')
    scored=tmp_path/'top60.gz'
    with gzip.open(scored,'wt') as f:
        for i in range(2):f.write(json.dumps(archive_row(i))+'\n')
    monkeypatch.setattr(sys,'argv',['builder','--root',str(tmp_path),'--scored-top60',str(scored),
        '--normalization',normalization,'--expected-rows','2'])
    module.main()
    output=directory/'reranker-20261114/R2/R2-two-epoch-blocks.jsonl'
    values=[json.loads(line) for line in output.open()]
    assert len(values)==4
    assert [r['r2_epoch_block'] for r in values]==[0,0,1,1]
    assert [r['query_id'] for r in values]==['0','1','0','1']
    assert values[0]['neg']!=values[2]['neg']
    assert all(len(r['neg_scores'])==10 for r in values)
    target=softmax(np.asarray([4.]+[0.]*10)/2)[0]
    actual=np.median([softmax(np.asarray(r['pos_scores']+r['neg_scores'])/2)[0] for r in values])
    assert actual==pytest.approx(target,abs=1e-7)
