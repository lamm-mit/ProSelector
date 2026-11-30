"""Leave-one-ortholog-out IGPS correction and matched baselines."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

AA = "ACDEFGHIKLMNPQRSTVWY"

def score(train,test):
    def design(d):
        return np.column_stack([np.ones(len(d)),d.esm]+[(d[col]==a).astype(float) for col in ['wt','aa'] for a in AA])
    X,T=design(train),design(test)
    mu=X[:,1].mean(); sd=X[:,1].std()
    for m in [X,T]: m[:,1]=(m[:,1]-mu)/sd
    predictions={'profile':test.profile.to_numpy(),'esm':test.esm.to_numpy()}
    fits=[]
    for arm in ['rate','categorical']:
        for use in [False,True]:
            blocks=[]
            for _,idx in train.groupby('bg').indices.items():
                bx=X[idx]; target=train.fitness.to_numpy()[idx]>0
                base=train.profile.to_numpy()[idx]*use
                blocks.append((bx,base-logsumexp(base),target))
            def obj(w):
                val=.025*w@w; grad=.05*w
                for bx,base,target in blocks:
                    logits=base+bx@w
                    z=logsumexp(logits); mass=np.exp(z) if arm=='rate' else 1.
                    val+=((mass if arm=='rate' else z)-logits[target].mean())/len(blocks)
                    grad+=(mass*np.exp(logits-z)@bx-bx[target].mean(0))/len(blocks)
                return val,grad
            fit=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':500})
            assert fit.success and np.max(np.abs(fit.jac))<1e-5
            name=arm+('_profile' if use else '_sequence')
            predictions[name]=T@fit.x+test.profile.to_numpy()*use
            fits.append(dict(arm=name,w=fit.x.tolist(),iterations=int(fit.nit),esm_mean=mu,esm_sd=sd))
    for use in [False,True]:
        a=np.column_stack([X,train.profile]) if use else X
        t=np.column_stack([T,test.profile]) if use else T
        w=np.linalg.solve(a.T@a+.05*len(a)*np.eye(a.shape[1]),a.T@train.fitness)
        name='predictor'+('_profile' if use else '_sequence')
        predictions[name]=t@w
        fits.append(dict(arm=name,w=w.tolist(),esm_mean=mu,esm_sd=sd))
    return predictions,fits
