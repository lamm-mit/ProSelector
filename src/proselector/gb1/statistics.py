"""Paired group statistics; estimands stay separate from pooled row averages.

Regression and root support follow the corrected Markus follow-up definitions.
"""
import numpy as np


def bootstrap_groups(frame,group,*,draws=2000,seed=101):
    if frame.empty or frame[group].isna().any() or not np.isfinite(frame.value).all():
        raise ValueError('Invalid bootstrap observations')
    means=frame.groupby(group,sort=True).value.mean()
    indices=np.random.default_rng(seed).integers(len(means),size=(draws,len(means)))
    samples=means.to_numpy()[indices].mean(1)
    low,high=np.quantile(samples,[.025,.975]) if len(means)>=2 else [np.nan,np.nan]
    return dict(estimate=float(means.mean()),ci_low=float(low),ci_high=float(high),
                groups=len(means),draws=samples,indices=indices,group_names=means.index.to_numpy(),
                interval_status='ok' if len(means)>=2 else 'unsupported_fewer_than_two_groups')


def regression(x,y,groups,group_uniform=True,draws=2000,seed=101):
    x=np.asarray(x,float);y=np.asarray(y,float);groups=np.asarray(groups,str)
    if x.ndim!=2 or y.shape!=(len(x),) or groups.shape!=y.shape:raise ValueError('Regression shapes')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite regression')
    names,g=np.unique(groups,return_inverse=True);counts=np.bincount(g);ng=len(names)
    w=1/counts[g] if group_uniform else np.ones(len(x))
    p=x.shape[1];xx=np.zeros((ng,p,p));xy=np.zeros((ng,p))
    np.add.at(xx,g,w[:,None,None]*x[:,:,None]*x[:,None,:]);np.add.at(xy,g,w[:,None]*x*y[:,None])
    if np.linalg.matrix_rank(xx.sum(0))<p:raise ValueError('Singular regression design')
    coef=np.linalg.solve(xx.sum(0),xy.sum(0))
    index=np.random.default_rng(seed).integers(ng,size=(draws,ng));boot=np.full((draws,p),np.nan)
    for start in range(0,draws,100):
        a=xx[index[start:start+100]].sum(1);b=xy[index[start:start+100]].sum(1)
        valid=np.linalg.matrix_rank(a)==p
        boot[start:start+len(a)][valid]=np.linalg.solve(a[valid],b[valid,:,None])[:,:,0]
    return dict(coefficients=coef,bootstrap_coefficients=boot,group_names=names,
                bootstrap_indices=index,weights=w,group_xx=xx,group_xy=xy)


def root_summary(coefficients,support):
    c=np.asarray(coefficients,float);lo,hi=map(float,support)
    if c.ndim!=2 or c.shape[1]!=2 or not lo<hi:raise ValueError('Invalid root inputs')
    identifiable=np.isfinite(c).all(1)&(np.abs(c[:,1])>1e-12)
    roots=np.full(len(c),np.nan);np.divide(-c[:,0],c[:,1],out=roots,where=identifiable)
    supported=identifiable&(roots>=lo)&(roots<=hi)
    q=np.quantile(roots[supported],[.025,.5,.975]) if supported.any() else [np.nan]*3
    return dict(draws=len(c),supported=int(supported.sum()),supported_fraction=float(supported.mean()),
                outside_support=int((identifiable&~supported).sum()),nonidentifiable=int((~identifiable).sum()),
                conditional_ci_low=float(q[0]),conditional_median=float(q[1]),conditional_ci_high=float(q[2]),roots=roots)


def simultaneous_band(prediction,bootstrap_prediction):
    valid=np.isfinite(bootstrap_prediction).all(1)
    if valid.sum()<2:return np.full_like(prediction,np.nan),np.full_like(prediction,np.nan),int(valid.sum())
    se=np.std(bootstrap_prediction[valid],axis=0,ddof=1);den=np.where(se>1e-14,se,1.)
    critical=np.quantile(np.max(np.abs((bootstrap_prediction[valid]-prediction)/den),axis=1),.95)
    return prediction-critical*se,prediction+critical*se,int(valid.sum())


def vertex_coefficients(result,draws=2000,seed=101):
    pairs=np.array([[int(x) for x in g.split(':')] for g in result['group_names']])
    positions=np.unique(pairs);ix=np.searchsorted(positions,pairs)
    sampled=np.random.default_rng(seed).integers(len(positions),size=(draws,len(positions)))
    mult=np.array([np.bincount(v,minlength=len(positions)) for v in sampled])
    weights=mult[:,ix[:,0]]*mult[:,ix[:,1]]
    a=np.einsum('bg,gij->bij',weights,result['group_xx']);b=weights@result['group_xy']
    p=b.shape[1];valid=np.linalg.matrix_rank(a)==p;coef=np.full((draws,p),np.nan)
    coef[valid]=np.linalg.solve(a[valid],b[valid,:,None])[:,:,0]
    return coef,sampled,positions


def frozen_bins(frame,draws=2000,seed=101):
    """Conditional means retain original full-population equal-group weights."""
    x=frame.residual.to_numpy(float);y=frame.difference.to_numpy(float)
    names,g=np.unique(frame.group_id.astype(str),return_inverse=True);ng=len(names)
    w=1/np.bincount(g)[g];bins=np.searchsorted(np.log([1.2,2,4]),x,side='right')
    bins[~np.isfinite(x)]=4
    indices=np.random.default_rng(seed).integers(ng,size=(draws,ng));rows=[]
    for b in range(5):
        mask=bins==b;den=np.bincount(g,weights=w*mask,minlength=ng);num=np.bincount(g,weights=w*mask*y,minlength=ng)
        mass=den.sum();bootden=den[indices].sum(1);valid=bootden>0
        boot=num[indices].sum(1)[valid]/bootden[valid];groups=int((den>0).sum())
        lo,hi=np.quantile(boot,[.025,.975]) if groups>=2 else [np.nan,np.nan]
        rows.append(dict(bin=b,panels=int(mask.sum()),groups=groups,coverage=mass/w.sum(),
                         mean_residual=float(np.average(x[mask],weights=w[mask])) if mass and b<4 else np.nan,
                         estimate=float(num.sum()/mass) if mass else np.nan,ci_low=lo,ci_high=hi,
                         contribution=float(num.sum()/w.sum()),valid_draws=int(valid.sum()),
                         status='ok' if mass else 'unsupported_empty_bin'))
    return rows
