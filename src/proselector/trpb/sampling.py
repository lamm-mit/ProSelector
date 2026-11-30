"""Original CTMC/AR algorithms with stateless, source-keyed draws and inverse-CDF actions."""
import math
import torch
def genotype_codes(digits):
    return (digits*torch.tensor([8000,400,20,1],device=digits.device)).sum(1)


def _logical_shift(x,n):return (x>>n)&((1<<(64-n))-1)


def uniforms(source_codes,attempts,step,seed,role):
    if role not in (0,1) or not 0<=step<128:raise ValueError('invalid random stream identity')
    keys=((source_codes[:,None]*1024+attempts[:,None])*512+step*3+
          torch.arange(3,device=source_codes.device)[None,:]+role*(1<<40)+seed*(1<<42))
    # SplitMix64; signed int64 arithmetic wraps, logical shifts preserve unsigned bits.
    x=keys+(-7046029254386353131)
    x=(x^_logical_shift(x,30))*(-4658895280553007687)
    x=(x^_logical_shift(x,27))*(-7723592293110705685)
    x=x^_logical_shift(x,31)
    u=((_logical_shift(x,11).to(torch.float64)+.5)/(1<<53)).float()
    eps=torch.finfo(torch.float32).eps
    return u.clamp(eps,1-eps)


def categorical(probabilities,u):
    if probabilities.ndim!=2 or u.shape!=(len(probabilities),):raise ValueError('categorical shape mismatch')
    total=probabilities.sum(1)
    if not torch.isfinite(probabilities).all() or (probabilities<0).any() or (total<=0).any():
        raise ValueError('invalid categorical probabilities')
    cdf=probabilities.float().cumsum(1)
    draw=u*cdf[:,-1]
    return (cdf<=draw[:,None]).sum(1).clamp_max(probabilities.shape[1]-1)


@torch.no_grad()
def sample(model,features,source,attempts,seed,role,arm,horizon=math.log(10000),cap=128):
    if arm not in ('flow','ar'):raise ValueError('unknown arm')
    codes=genotype_codes(source);current=source.clone();clock=torch.zeros(len(source),device=source.device)
    alive=torch.ones(len(source),device=source.device,dtype=torch.bool)
    sf=features(codes);conditions=torch.ones(len(source),device=source.device)
    examples=0;batches=0
    for step in range(cap if arm=='flow' else 2):
        active=torch.nonzero(alive,as_tuple=False).flatten()
        if not len(active):break
        draws=uniforms(codes[active],attempts[active],step,seed,role)
        if arm=='flow':
            bound=2-(current[active]!=source[active]).sum(1)
            proposed=clock[active]-draws[:,0].log()/bound
            clock[active]=proposed
            inside=proposed<horizon;alive[active[~inside]]=False
            active=active[inside];bound=bound[inside];draws=draws[inside]
            if not len(active):continue
            t=-torch.expm1(-clock[active])
        else:t=torch.zeros(len(active),device=source.device)
        out=model(sf[active],features(genotype_codes(current[active])),source[active],current[active],t,conditions[active])
        examples+=len(active);batches+=1
        if arm=='flow':
            if ((out['total']<0)|(out['total']>bound+1e-5)).any():raise ValueError('invalid thinning bound')
            accept=draws[:,1]*bound<out['total'];probs=out['r']
        else:
            accept=draws[:,1]>=out['stop'];alive[active[~accept]]=False;probs=out['edit_probs']
        accepted=active[accept]
        if len(accepted):
            actions=categorical(probs[accept],draws[accept,2]);pos=actions//20;aa=actions%20
            if (current[accepted,pos]!=source[accepted,pos]).any() or (aa==source[accepted,pos]).any():
                raise ValueError('illegal sampled event')
            current[accepted,pos]=aa
            finished=(current[accepted]!=source[accepted]).sum(1)>=2
            alive[accepted[finished]]=False
    return dict(current=current,valid=~alive if arm=='flow' else torch.ones_like(alive),
                forward_examples=examples,forward_batches=batches)
