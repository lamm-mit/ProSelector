"""Controlled sequence-input/support interventions on fixed candidate paths."""
import numpy as np
from scipy.special import logsumexp
from .config import AA, WT


def normalized_ratio(log_h, legal, events):
    h=np.asarray(log_h,dtype=np.float64)
    legal=np.asarray(legal)
    events=np.asarray(events)
    if h.ndim!=3 or h.shape[0]!=2 or legal.shape!=h.shape[1:] or legal.dtype!=bool or events.shape!=(h.shape[1],):
        raise ValueError('Scoring shape or mask type')
    if not np.issubdtype(events.dtype,np.integer) or ((events<0)|(events>=h.shape[2])).any():
        raise ValueError('Invalid event index')
    if np.isnan(h).any() or np.isposinf(h).any():
        raise ValueError('Nonfinite rate')
    if not np.array_equal(np.isfinite(h[0])&legal,np.isfinite(h[1])&legal):
        raise ValueError('Condition support differs')
    masked=np.where(legal[None,:,:],h,-np.inf)
    selected=masked[:,np.arange(len(events)),events]
    if not np.isfinite(selected).all():
        raise ValueError('Illegal selected event')
    z=logsumexp(masked,axis=-1)
    local=selected[0]-selected[1]
    norm=z[0]-z[1]
    return local-norm,local,norm


def make_steps(source,target,*,mode,positions,initial_legal_sites):
    if len(source)!=56 or len(target)!=56 or source[0]!=WT[0] or target[0]!=WT[0] or not set(source+target)<=set(AA):
        raise ValueError('Canonical full-domain endpoints required')
    if mode not in ('dynamic','frozen_parent','fixed_support','reference_context'):
        raise ValueError('Unknown intervention')
    changed={i for i,(a,b) in enumerate(zip(source,target)) if a!=b}
    legal=tuple(sorted(initial_legal_sites))
    if len(set(positions))!=len(positions) or set(positions)!=changed or not changed or not changed<=set(legal):
        raise ValueError('Missing, duplicate or protected edit')
    if len(set(legal))!=len(legal) or any(i<1 or i>55 for i in legal):
        raise ValueError('Illegal position support')
    if mode=='reference_context' and (len(changed)!=1 or any(source[i]!=WT[i] for i in legal)):
        raise ValueError('Reference intervention requires original one-jump support')
    current=list(source);visited=set();rows=[]
    for pos in positions:
        actual=''.join(current)
        state=actual if mode=='dynamic' else WT if mode=='reference_context' else source
        sites=legal if mode=='fixed_support' else tuple(i for i in legal if i not in visited)
        rows.append({'actual_sequence':actual,'network_sequence':state,'event':(pos-1)*20+AA.index(target[pos]),
                     'legal_sites':sites})
        current[pos]=target[pos];visited.add(pos)
    assert ''.join(current)==target
    return rows


def ordered_changes(source,target,order_id):
    changed={i for i,(a,b) in enumerate(zip(source,target)) if a!=b}
    if order_id=='ascending':order=list(range(1,56))
    elif order_id=='descending':order=list(range(55,0,-1))
    elif order_id.startswith('perm'):
        order=np.random.default_rng(int(order_id[4:])).permutation(np.arange(1,56)).tolist()
    else:raise ValueError('Unknown path order')
    return [p for p in order if p in changed]


def logh_for_sequences(model,tokenizer,sequences,batch_size=64):
    """No labels; complete full-domain event tables, before visited masks."""
    import torch
    from .adaptation import forward_extended
    model.eval();device=model.aa_ids.device;outputs=[]
    with torch.no_grad():
        for start in range(0,len(sequences),batch_size):
            tokens=tokenizer(sequences[start:start+batch_size],return_tensors='pt')['input_ids'].to(device)
            available=torch.zeros_like(tokens,dtype=torch.bool);available[:,2:57]=True
            outputs.append(np.stack([forward_extended(model,tokens,available,t=.5,condition=c).reshape(-1,58,20)[:,2:57].flatten(1).cpu().numpy()
                                     for c in (1.,0.)],axis=0))
    return np.concatenate(outputs,axis=1)


def score_paths(model,jobs,*,mode,order_id,tokenizer=None,return_steps=False):
    import pandas as pd
    if tokenizer is None:
        from .config import MODEL, REVISION
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    rows=[];owners=[]
    for i,job in enumerate(jobs.itertuples()):
        sites=tuple(p for p in range(1,56) if job.source_sequence[p]==WT[p]) if job.assay=='olson' else tuple(range(1,56))
        steps=make_steps(job.source_sequence,job.target_sequence,mode=mode,
                         positions=ordered_changes(job.source_sequence,job.target_sequence,order_id),initial_legal_sites=sites)
        rows.extend(steps);owners.extend([i]*len(steps))
    if not rows:raise ValueError('Empty scoring job')
    sequences,inverse=np.unique(np.array([s['network_sequence'] for s in rows]),return_inverse=True)
    h=logh_for_sequences(model,tokenizer,sequences.tolist())
    totals=np.zeros((len(jobs),3),dtype=np.float64);proof=[]
    proof_steps=np.zeros(len(jobs),dtype=int)
    for start in range(0,len(rows),2048):
        selected_rows=rows[start:start+2048]
        mask=np.zeros((len(selected_rows),55,20),bool)
        for j,row in enumerate(selected_rows):
            for pos in row['legal_sites']:
                mask[j,pos-1,:]=True
                mask[j,pos-1,AA.index(row['network_sequence'][pos])]=False
        events=np.array([s['event'] for s in selected_rows])
        score,local,norm=normalized_ratio(h[:,inverse[start:start+len(selected_rows)]],mask.reshape(len(selected_rows),-1),events)
        np.add.at(totals,np.array(owners[start:start+len(selected_rows)]),np.column_stack([score,local,norm]))
        if return_steps:
            hh=h[:,inverse[start:start+len(selected_rows)]].astype(np.float64)
            chosen=hh[:,np.arange(len(events)),events]
            zz=logsumexp(np.where(mask.reshape(1,len(selected_rows),-1),hh,-np.inf),axis=-1)
            for j,row in enumerate(selected_rows):
                import hashlib
                owner=owners[start+j]
                proof.append(dict(job_index=owner,step=int(proof_steps[owner]),**row,score=float(score[j]),
                                  network_sequence_sha256=hashlib.sha256(row['network_sequence'].encode()).hexdigest(),
                                  legal_mask_sha256=hashlib.sha256(mask[j].tobytes()).hexdigest(),
                                  logh_positive=float(chosen[0,j]),logh_negative=float(chosen[1,j]),
                                  logz_positive=float(zz[0,j]),logz_negative=float(zz[1,j]),
                                  logh_ratio=float(local[j]),logz_ratio=float(norm[j])))
                proof_steps[owner]+=1
    result=jobs[['assay','source_id','candidate_id']].copy()
    result['intervention']=mode;result['order_id']=order_id
    result[['score','sum_logh_ratio','sum_logz_ratio']]=totals
    result['steps']=np.bincount(owners,minlength=len(jobs))
    return (result,pd.DataFrame(proof)) if return_steps else result
