"""Explicit inference extension of the archived one-jump model; no old files changed."""
import torch
from torch.nn import functional as F


def action_mask(tokens,aa_ids,available_sites):
    if tokens.ndim!=2 or tokens.shape[1]!=58 or available_sites.shape!=tokens.shape:
        raise ValueError('56-residue token layout required')
    if available_sites.dtype!=torch.bool:raise ValueError('boolean position mask required')
    if available_sites[:,[0,1,57]].any():raise ValueError('immutable positions enabled')
    if not torch.isin(tokens[:,1:57],aa_ids).all():raise ValueError('noncanonical residue')
    return available_sites[:,:,None]&(tokens[:,:,None]!=aa_ids[None,None,:])


def categorical_loss(log_h,target):
    if log_h.ndim!=2 or target.shape!=(len(log_h),):raise ValueError('loss shape')
    selected=log_h.gather(1,target[:,None]).squeeze(1)
    if not torch.isfinite(selected).all():raise ValueError('illegal target')
    loss=(torch.logsumexp(log_h,1)-selected).mean()
    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
    return loss


def forward_extended(model,tokens,available_sites,*,t=.5,condition=1.):
    """Identical network equations; explicit legal mask permits high-order sources.

    This is rollout extrapolation of a one-jump-trained policy, not a model
    trained on high-order measured trajectories. Caller protects visited sites.
    """
    if not torch.equal(tokens[:,[0,1,57]],model.reference_tokens[[0,1,57]].expand(len(tokens),3)):
        raise ValueError('immutable tokens differ')
    legal=action_mask(tokens,model.aa_ids,available_sites)
    if not legal.flatten(1).any(1).all():raise ValueError('terminal state must not be forwarded')
    batch=len(tokens);device=tokens.device
    times=torch.as_tensor(t,device=device,dtype=torch.float32).reshape(-1).expand(batch)
    conditions=torch.as_tensor(condition,device=device,dtype=torch.float32).reshape(-1).expand(batch)
    if not torch.isfinite(times).all() or ((times<0)|(times>=1)).any() or not torch.isfinite(conditions).all():raise ValueError('invalid condition/time')
    encoded=model.condition_encoder(torch.stack([times,conditions,torch.ones_like(times)],1))
    if any(b.condition is not None for b in model.blocks):raise RuntimeError('concurrent model use')
    try:
        for block in model.blocks:block.condition=encoded
        hidden=model.esm(tokens,attention_mask=torch.ones_like(tokens),return_dict=True).last_hidden_state
    finally:
        for block in model.blocks:block.condition=None
    raw=model.site_rate(hidden).squeeze(-1).float()
    log_rate=torch.where(raw<-20,raw,F.softplus(raw).clamp_min(torch.finfo(raw.dtype).tiny).log())
    logits=model.sub_tokens(hidden).float().index_select(-1,model.aa_ids)
    same=tokens[:,:,None]==model.aa_ids[None,None,:]
    log_token=F.log_softmax(logits.masked_fill(same,-torch.inf),dim=-1)
    return (log_rate[:,:,None]+log_token).masked_fill(~legal,-torch.inf).flatten(1)
