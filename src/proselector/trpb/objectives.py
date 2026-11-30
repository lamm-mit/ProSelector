"""Conditional substitution rate matching and the matched next-edit objective."""
import numpy as np
import torch


def toy_path(t):
    p=np.array([(1-t)**2,t*(1-t),t*(1-t),t*t]);q=np.zeros((4,4))
    q[0,1]=q[0,2]=q[1,3]=q[2,3]=1/(1-t)
    np.fill_diagonal(q,-q.sum(1))
    return p,q


def interpolate(source,target,t,generator=None):
    reveal=torch.rand(source.shape,device=source.device,generator=generator)<t[:,None]
    current=torch.where(reveal,target,source)
    remaining=torch.zeros((*source.shape,20),device=source.device,dtype=torch.float32)
    remaining.scatter_(2,target[:,:,None],(current!=target).float()[:,:,None])
    return current,remaining


def rate_loss(log_r,remaining,legal):
    remaining=remaining.reshape_as(log_r)
    safe=torch.where(legal,log_r,torch.zeros_like(log_r))
    return ((safe.exp()*legal).sum(1)-(remaining*safe).sum(1)).mean()


def ar_loss(log_edit,log_stop,remaining,path_weights=None):
    remaining=remaining.reshape_as(log_edit);n=remaining.sum(1)
    safe=torch.where(remaining>0,log_edit,torch.zeros_like(log_edit))
    edit=-(remaining*safe).sum(1)/n.clamp_min(1)
    losses=torch.where(n>0,edit,-log_stop)
    if path_weights is not None:losses=losses*path_weights
    return losses.mean()
