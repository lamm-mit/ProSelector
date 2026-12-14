"""Matched optimization for the four GB1 objectives."""
import torch

def loss_for(objective,model,batch,times):
    if objective in ('pair','potential'):
        logits=model(batch['source_tokens'],batch['target_tokens'],times)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits,batch['qualifies'].float())
    if objective not in ('flow','ar'):raise ValueError('Unknown training objective')
    logh=model(batch['source_tokens'],t=times,requested_delta_z=batch['qualifies'],condition_present=True)['log_h']
    if objective=='flow':
        from .objective import bridge_loss
        return bridge_loss(logh,batch['events']).mean()
    from .adaptation import categorical_loss
    return categorical_loss(logh,batch['events'])


def optimizer_step(objective,model,optimizer,batch,times,microbatch=64):
    n=len(times);optimizer.zero_grad(set_to_none=True);total=0.
    for start in range(0,n,microbatch):
        stop=min(n,start+microbatch);b={k:v[start:stop] for k,v in batch.items()}
        loss=loss_for(objective,model,b,times[start:stop])
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        (loss*((stop-start)/n)).backward();total+=float(loss.detach())*(stop-start)/n
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
    if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
    optimizer.step()
    return {'loss':total,'grad_norm':float(norm.detach())}

import numpy as np

def epoch_schedule(n,seed,epoch):
    if n<=0 or epoch<0:raise ValueError('invalid schedule size/epoch')
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,20261119]))
    return rng.permutation(n),rng.random(n,dtype=np.float32)
