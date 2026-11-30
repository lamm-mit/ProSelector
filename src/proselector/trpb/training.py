"""Original mini-batch update and learning-rate schedule."""
import math
import torch
from .objectives import interpolate, rate_loss, ar_loss
from .sampling import genotype_codes

def scheduled_lr(step,total,base):
    warmup=math.ceil(total*.01)
    if step<warmup:return base*(step+1)/warmup
    return base*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))


def update(model,optimizer,cache,batch,rng,arm):
    if set(batch)!=set(['source','target','condition']):raise ValueError('optimizer batch schema mismatch')
    source,target=batch['source'],batch['target']
    t=torch.rand(len(source),device=source.device,generator=rng)
    current,remaining=interpolate(source,target,t,rng)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=source.device.type,dtype=torch.bfloat16,enabled=source.device.type=='cuda'):
        output=model(cache[genotype_codes(source)],cache[genotype_codes(current)],source,current,t,batch['condition'])
        if arm=='flow':loss=rate_loss(output['log_r'],remaining,output['legal'])
        elif arm=='ar':loss=ar_loss(output['log_edit'],output['log_stop'],remaining,(target!=source).sum(1)+1)
        else:raise ValueError('unknown arm')
    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
    loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    return dict(loss=float(loss.detach()),grad_norm=float(grad.detach()))
