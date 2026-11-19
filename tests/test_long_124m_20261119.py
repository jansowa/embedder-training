import importlib.util
import sys
from pathlib import Path

def module():
    directory=Path(__file__).resolve().parents[1]/'experiments/polish-splade-2026-10/queues'
    sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location('long124m',directory/'queue_5070_long_124m_20261119.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def arm(score,new):return {'measurement':{'tiny10':{'score':score}},'control':{'new_negatives_fraction':new}}

def test_cycle_three_requires_both_strict_gain_and_thirty_percent_refresh():
    m=module();one=arm(64.62,None)
    assert m.should_run_third(one,arm(64.620001,.30))
    assert not m.should_run_third(one,arm(64.62,.99))
    assert not m.should_run_third(one,arm(65,.299999))
    assert not m.should_run_third(one,arm(64.61,.99))

def test_cycle_recipe_preserves_physical_batch_and_regularization():
    import yaml
    root=Path(__file__).resolve().parents[1]/'experiments/polish-splade-2026-10/configs/long-msmarco-124m-20261119'
    for cycle in (1,2,3):
        cfg=yaml.safe_load((root/f'cycle-{cycle}.yaml').read_text())
        st=cfg['sentence_transformers']
        assert (st['train_batch_size'],st['gradient_accumulation_steps'],st['max_seq_length'])==(2,16,512)
        assert st['query_regularizer_weight']==.00005 and st['warmup_ratio']==.1 and st['lr_scheduler_type']=='linear'
        h=cfg['hparams'][0]
        assert float(h['learning_rate'])==2e-5 and h['num_train_epochs']==1
        assert h['document_regularizer_weight']==.001 and h['loss']=='sparse_distill_kl_div'
