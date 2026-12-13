"""CPU-only checks for the optional R2 loss and per-epoch candidate blocks."""
from types import SimpleNamespace
import pytest

torch=pytest.importorskip('torch')
pytest.importorskip('sentence_transformers')


def test_margin_term_handles_all_negatives_and_has_finite_gradients():
    from training.backends.splade_kl_margin import SparseKLPlusMarginMSELoss
    model=SimpleNamespace()
    # Student positive margin=2 against both negatives; teacher margins=1 and3.
    emb=[torch.tensor([[1.,0.]],requires_grad=True),torch.tensor([[2.,0.]],requires_grad=True),
         torch.tensor([[0.,1.]],requires_grad=True),torch.tensor([[0.,2.]],requires_grad=True)]
    labels=torch.tensor([[4.,3.,1.]])
    kl=SparseKLPlusMarginMSELoss(model,margin_mse_weight=0).compute_loss_from_embeddings(emb,labels)
    value=SparseKLPlusMarginMSELoss(model,margin_mse_weight=.05).compute_loss_from_embeddings(emb,labels)
    assert float(value-kl)==pytest.approx(.05,abs=1e-6)
    value.backward()
    assert all(e.grad is not None and torch.isfinite(e.grad).all() for e in emb)
    with pytest.raises(ValueError):
        SparseKLPlusMarginMSELoss(model).compute_loss_from_embeddings(emb,labels[:,:2])


def test_epoch_blocks_work_through_accelerate_and_resume_at_same_epoch():
    from datasets import Dataset
    from sentence_transformers.sampler import NoDuplicatesBatchSampler
    from accelerate.data_loader import prepare_data_loader
    from training.backends.splade_epoch_blocks import EpochBlockBatchSampler
    from torch.utils.data import DataLoader
    rows=[{'anchor':f'q-{i%3}','positive':f'p-{i}','negative':f'neg-{block}-{i}',
           'label':float(block)} for block in range(2) for i in range(6)]
    data=Dataset.from_list(rows)
    def factory(subset):
        return NoDuplicatesBatchSampler(subset,batch_size=2,drop_last=False,
            valid_label_columns=['label'],generator=torch.Generator(),seed=42)
    sampler=EpochBlockBatchSampler(data,2,False,factory,2)
    loader=prepare_data_loader(DataLoader(data,batch_sampler=sampler,collate_fn=lambda x:x),
        device=torch.device('cpu'),num_processes=1,process_index=0,put_on_device=False)
    loader.set_epoch(0); first=list(loader)
    loader.set_epoch(1); second=list(loader)
    assert len(loader)==3
    assert sum(map(len,first))==sum(map(len,second))==6
    assert all(row['label']==0 for batch in first for row in batch)
    assert all(row['label']==1 for batch in second for row in batch)
    assert all(len({r['anchor'] for r in batch})==len(batch) for batch in first+second)
    loader.set_epoch(1); assert list(loader)==second


def test_new_loss_uses_teacher_score_layout():
    from training.backends.sentence_transformers_backend import _splade_base_loss_name,SPLADE_SCORES_LAYOUT_LOSSES
    assert _splade_base_loss_name({'loss':'sparse_kl_plus_margin_mse'}) in SPLADE_SCORES_LAYOUT_LOSSES
