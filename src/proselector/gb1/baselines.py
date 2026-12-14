"""Sparse additive/pairwise ridge features used by the GB1 controls."""
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from .config import AA, WT

def pair_index(p,q,a,b,n):
    p,q,a,b=np.asarray(p),np.asarray(q),np.asarray(a),np.asarray(b)
    reverse=p>q
    lo=np.minimum(p,q);hi=np.maximum(p,q)
    first=np.where(reverse,b,a);second=np.where(reverse,a,b)
    return (lo*(2*n-lo-1)//2+hi-lo-1)*400+first*20+second


def sequence_features(sequences,reference=WT,order=2):
    if order not in [1,2]:raise ValueError('interaction order')
    n=len(reference)-1;columns=n*20+(n*(n-1)//2*400 if order==2 else 0)
    row=[];col=[]
    for i,s in enumerate(sequences):
        if len(s)!=len(reference) or s[0]!=reference[0] or not set(s)<=set(AA):raise ValueError('sequence construct')
        changed=[(p,AA.index(a)) for p,(a,b) in enumerate(zip(s[1:],reference[1:])) if a!=b]
        for p,a in changed:row.append(i);col.append(p*20+a)
        if order==2:
            for left,(p,a) in enumerate(changed):
                for q,b in changed[left+1:]:row.append(i);col.append(n*20+int(pair_index(p,q,a,b,n)))
    return sparse.csr_matrix((np.ones(len(row)),(row,col)),shape=(len(sequences),columns))


def fit_ridge(x,y,alpha):
    with threadpool_limits(limits=2):
        return Ridge(alpha=float(alpha),fit_intercept=True,solver='lsqr',tol=1e-9,max_iter=5000).fit(x,y)
