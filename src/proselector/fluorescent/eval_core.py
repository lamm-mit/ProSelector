"""Paired source-weighted metrics and explicit residual attribution units."""
import numpy as np


def source_metrics(selected,y,threshold):
    selected=np.asarray(selected)
    if selected.ndim==2:selected=selected[:,None,:]
    if selected.ndim!=3 or (selected < -1).any():raise ValueError('invalid selection shape')
    valid=selected>=0;ids=np.maximum(selected,0)
    values=np.asarray(y)[ids]
    if not np.isfinite(values[valid]).all():raise ValueError('selected outcome unavailable')
    hits=valid&(values>=threshold)
    count=valid.sum((1,2))
    total=np.where(valid,values,0.).sum((1,2))
    mean=np.divide(total,count,out=np.full(len(count),np.nan),where=count>0)
    return dict(hits=hits.sum(2).mean(1),filled=valid.sum(2).mean(1),selected_mean=mean,
                selected_sum=np.where(valid,values,0.).sum(2).mean(1))


def paired_contrast(a,b,groups,draws=2000,seed=101):
    delta=np.asarray(a,float)-np.asarray(b,float);groups=np.asarray(groups)
    if delta.ndim!=1 or delta.shape!=groups.shape or not len(delta) or not np.isfinite(delta).all():
        raise ValueError('invalid paired arrays')
    labels,index=np.unique(groups,return_inverse=True)
    sums=np.bincount(index,weights=delta);counts=np.bincount(index)
    rng=np.random.default_rng(seed)
    samples=rng.integers(len(labels),size=(draws,len(labels)))
    bootstrap=sums[samples].sum(1)/counts[samples].sum(1)
    lo,hi=np.quantile(bootstrap,[.025,.975])
    return dict(difference=float(delta.mean()),ci_low=float(lo),ci_high=float(hi),
                groups=len(labels),parents=len(delta),bootstrap_draws=draws,bootstrap_seed=seed)


def variant_attribution(a,b,qualified,bin_ids,n_bins):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.ndim!=3:raise ValueError('unmatched selection panels')
    result=np.zeros(n_bins,float)
    for sign,selection in [(1,a),(-1,b)]:
        valid=selection>=0;ids=np.maximum(selection,0)
        contribute=valid&np.asarray(qualified)[ids]
        assigned=np.asarray(bin_ids)[ids][contribute]
        if ((assigned<0)|(assigned>=n_bins)).any():raise ValueError('qualifying selection lacks a residual bin')
        result+=sign*np.bincount(assigned,minlength=n_bins)
    # Unit: qualifying endpoints per original panel of ten slots. Dividing by
    # another ten instead gives a qualification-rate difference. Never divide
    # by filled slots or only by selections falling in a particular bin.
    return result/(a.shape[0]*a.shape[1])


def bin_edges(validation_values,bins=10):
    values=np.asarray(validation_values,float)
    values=values[np.isfinite(values)]
    if not len(values):raise ValueError('no validation support for bins')
    if np.ptp(values)==0:return np.array([-np.inf,np.inf])
    inner=np.unique(np.quantile(values,np.linspace(0,1,bins+1)[1:-1]))
    return np.r_[-np.inf,inner,np.inf]


def assign_bins(values,edges):
    values=np.asarray(values,float);edges=np.asarray(edges,float)
    if len(edges)<2 or not (np.diff(edges)>0).all():raise ValueError('invalid bin boundaries')
    result=np.searchsorted(edges[1:-1],values,side='right').astype(int)
    result[~np.isfinite(values)]=-1
    return result


def slope(x,y,groups,draws=2000,seed=101):
    x,y,groups=np.asarray(x,float),np.asarray(y,float),np.asarray(groups)
    if not (x.shape==y.shape==groups.shape) or x.ndim!=1:raise ValueError('unmatched slope inputs')
    valid=np.isfinite(x)&np.isfinite(y);x,y,groups=x[valid],y[valid],groups[valid]
    if len(x)<2 or np.ptp(x)<=1e-12*max(1.,float(np.max(np.abs(x)))):
        raise ValueError('constant or unsupported residual coordinate')
    _,index=np.unique(groups,return_inverse=True)
    # Center once to avoid subtracting nearly equal large second moments.
    xc=x-x.mean();yc=y-y.mean()
    stats=np.column_stack([np.bincount(index),np.bincount(index,weights=xc),
                           np.bincount(index,weights=yc),np.bincount(index,weights=xc*xc),
                           np.bincount(index,weights=xc*yc)])
    def estimate(total):
        n,sx,sy,sxx,sxy=np.moveaxis(total,-1,0)
        denominator=sxx-sx*sx/n
        return np.divide(sxy-sx*sy/n,denominator,out=np.full_like(denominator,np.nan,dtype=float),where=denominator>1e-24)
    beta=float(estimate(stats.sum(0)))
    rng=np.random.default_rng(seed)
    sampled=rng.integers(len(stats),size=(draws,len(stats)))
    bs=estimate(stats[sampled].sum(1));finite=np.isfinite(bs)
    lo,hi=np.quantile(bs[finite],[.025,.975]) if finite.any() else (np.nan,np.nan)
    return dict(slope=beta,intercept=float(y.mean()-beta*x.mean()),ci_low=float(lo),ci_high=float(hi),
                x_min=float(x.min()),x_max=float(x.max()),x_std=float(x.std()),
                pools=len(x),groups=len(stats),bootstrap_draws=draws,finite_bootstrap_draws=int(finite.sum()))
