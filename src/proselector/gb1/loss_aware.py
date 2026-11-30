"""Whole-example-weighted one-jump rate matching and matched categorical loss."""
import math
import torch


def raw_weights(delta):
    if not torch.is_floating_point(delta) or not torch.isfinite(delta).all():raise ValueError('finite floating effects required')
    return 1+torch.clamp(torch.clamp(-delta,min=0)/math.log(2),max=4)


def validate(log_h,target_event,weight):
    if log_h.ndim!=2 or target_event.shape!=(len(log_h),) or weight.shape!=(len(log_h),):raise ValueError('loss shapes')
    if target_event.dtype!=torch.long or (target_event<0).any() or (target_event>=log_h.shape[1]).any():raise ValueError('target indices')
    if torch.isnan(log_h).any() or torch.isposinf(log_h).any():raise ValueError('nonfinite rates')
    chosen=log_h.gather(1,target_event[:,None]).squeeze(1)
    if not torch.isfinite(chosen).all() or not torch.isfinite(weight).all() or (weight<=0).any():raise ValueError('masked target/invalid weight')
    return chosen


def weighted_flow_loss(log_h,target_event,weight):
    chosen=validate(log_h,target_event,weight)
    loss=(weight*(log_h.exp().sum(1)-chosen)).mean()
    if not torch.isfinite(loss):raise ValueError('nonfinite flow objective')
    return loss


def weighted_categorical_loss(log_h,target_event,weight):
    chosen=validate(log_h,target_event,weight)
    loss=(weight*(torch.logsumexp(log_h,1)-chosen)).mean()
    if not torch.isfinite(loss):raise ValueError('nonfinite categorical objective')
    return loss


def score_ratio(positive,negative):
    if positive.shape!=negative.shape or positive.ndim!=2:raise ValueError('score shapes')
    mask=torch.isfinite(positive)
    if not torch.equal(mask,torch.isfinite(negative)) or not mask.any(1).all():raise ValueError('legal masks differ/empty')
    if any(torch.isnan(x).any() or torch.isposinf(x).any() for x in [positive,negative]):raise ValueError('invalid scores')
    p=positive-torch.logsumexp(positive,1,keepdim=True);n=negative-torch.logsumexp(negative,1,keepdim=True)
    result=torch.full_like(p,-torch.inf);result[mask]=p[mask]-n[mask]
    return result


def bridge_rates(log_h,t,terminal=False):
    if not math.isfinite(t) or not 0<=t<=1 or (not terminal and t==1):raise ValueError('invalid path time')
    if torch.isnan(log_h).any() or torch.isposinf(log_h).any():raise ValueError('invalid propensities')
    return torch.zeros_like(log_h) if terminal else log_h.exp()/(1-t)
