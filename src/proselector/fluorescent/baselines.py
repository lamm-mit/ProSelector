import itertools
import numpy as np

def design_matrix(codes,order,n_sites=13):
    masks=[sum(1<<j for j in subset) for k in range(1,order+1)
           for subset in itertools.combinations(range(n_sites),k)]
    parity=np.array([(-1)**i.bit_count() for i in range(2**n_sites)],dtype=np.int8)
    x=parity[np.asarray(codes,dtype=np.int64)[:,None]&np.asarray(masks)[None,:]].astype(float)
    return x,masks


def fit_ridge(x,y,weights,alpha):
    x,y,w=np.asarray(x,float),np.asarray(y,float),np.asarray(weights,float)
    if x.ndim!=2 or len(x)!=len(y) or len(y)!=len(w) or not (w>=0).all() or not (w>0).any():
        raise ValueError('invalid ridge inputs')
    if not all(np.isfinite(v).all() for v in [x,y,w]) or alpha<=0:
        raise ValueError('nonfinite ridge inputs or nonpositive regularization')
    w=w/w[w>0].mean()
    xm=np.average(x,axis=0,weights=w);ym=np.average(y,weights=w)
    xc=x-xm;yc=y-ym
    gram=xc.T@(w[:,None]*xc)
    gram.flat[::len(gram)+1]+=alpha
    rhs=xc.T@(w*yc)
    beta=np.linalg.solve(gram,rhs)
    err=float(np.linalg.norm(gram@beta-rhs)/max(1.,np.linalg.norm(rhs)))
    if err>1e-9:raise ValueError('ridge normal-equation residual too large')
    return dict(coef=beta,intercept=float(ym-xm@beta),normal_equation_relative_residual=err)
