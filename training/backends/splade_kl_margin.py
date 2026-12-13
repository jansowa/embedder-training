"""KL plus MarginMSE over the same embeddings; FLOPS stays in outer SpladeLoss."""
from typing import Any
import math
import torch
from torch import nn, Tensor


class SparseKLPlusMarginMSELoss(nn.Module):
    def __init__(self, model: Any, *, temperature: float = 2., margin_mse_weight: float = .05):
        super().__init__()
        from sentence_transformers.sparse_encoder.losses import SparseDistillKLDivLoss
        if not math.isfinite(margin_mse_weight) or margin_mse_weight < 0:
            raise ValueError('margin_mse_weight must be finite and nonnegative')
        self.kl=SparseDistillKLDivLoss(model,temperature=temperature)
        self.temperature=temperature
        self.margin_mse_weight=margin_mse_weight

    def compute_loss_from_embeddings(self, embeddings: list[Tensor], labels: Tensor) -> Tensor:
        if len(embeddings)<3 or labels is None:
            raise ValueError('Expected query, positive, negatives and KL teacher-score labels')
        if labels.ndim!=2 or labels.shape[1]!=len(embeddings)-1:
            raise ValueError('Teacher-score columns must match positive and all negatives')
        kl=self.kl.compute_loss_from_embeddings(embeddings,labels)
        if self.margin_mse_weight==0:
            return kl
        query=embeddings[0].float()
        scores=torch.stack([(query*value.float()).sum(dim=-1) for value in embeddings[1:]],dim=1)
        student=scores[:,:1]-scores[:,1:]
        teacher=labels.float()[:,:1]-labels.float()[:,1:]
        return kl+self.margin_mse_weight*torch.nn.functional.mse_loss(student,teacher)

    def forward(self,*args,**kwargs):
        raise AttributeError('Use inside SpladeLoss/CachedSpladeLoss')

    def get_config_dict(self):
        return dict(temperature=self.temperature,margin_mse_weight=self.margin_mse_weight)

    @property
    def citation(self):return ''
