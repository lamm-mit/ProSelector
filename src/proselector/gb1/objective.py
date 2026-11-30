"""Exact state-averaged one-jump conditional CTMC rate objective."""
import torch


def bridge_loss(log_h,target_event,example_weight=None):
    if log_h.ndim!=2 or target_event.shape!=(log_h.shape[0],):
        raise ValueError('expected BxE propensities and B event indices')
    if target_event.dtype!=torch.long or (target_event<0).any() or (target_event>=log_h.shape[1]).any():
        raise ValueError('invalid target index')
    selected=log_h.gather(1,target_event[:,None]).squeeze(1)
    if not torch.isfinite(selected).all() or torch.isnan(log_h).any() or torch.isposinf(log_h).any():
        raise ValueError('nonfinite propensity or masked target')
    # -inf is allowed only for illegal events, where exp(-inf)=0.
    loss=log_h.exp().sum(dim=1)-selected
    if example_weight is not None:
        if example_weight.shape!=loss.shape or not torch.isfinite(example_weight).all() or (example_weight<=0).any():
            raise ValueError('invalid whole-example weights')
        loss=loss*example_weight
    if not torch.isfinite(loss).all():
        raise ValueError('nonfinite CTMC objective')
    return loss
