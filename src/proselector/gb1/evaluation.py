"""Evaluation primitives and fixed, explicitly paired selection rules."""
import numpy as np
import pandas as pd
from .config import ENDPOINTS


def select_top(scores,hashes,fraction):
    scores=np.asarray(scores);hashes=np.asarray(hashes)
    if scores.ndim!=1 or hashes.shape!=scores.shape or not len(scores) or not 0<fraction<=1:
        raise ValueError('Invalid selection request')
    if not np.isfinite(scores).all() or len(set(hashes))!=len(hashes):raise ValueError('Nonfinite score or duplicate tie identity')
    n=int(np.ceil(fraction*len(scores)))
    return np.lexsort((hashes,-scores))[:n]


def pool_metrics(pool,selected_ids,assay):
    if len(pool)<2:return dict(status='unsupported',reason='fewer than two candidates',candidate_count=len(pool))
    selected_ids=list(selected_ids)
    if not pool.candidate_id.is_unique or not selected_ids or len(set(selected_ids))!=len(selected_ids):
        raise ValueError('Invalid selected identities')
    selected=pool.set_index('candidate_id').loc[selected_ids]
    result=dict(status='ok',candidate_count=len(pool),selected_count=len(selected),actual_fraction=len(selected)/len(pool))
    if assay=='olson':
        if not np.isfinite(selected.delta).all():raise ValueError('Invalid local outcome')
        result.update(success=float((selected.delta>=np.log(1.2)).mean()),
                      large_loss=float((selected.delta<=-np.log(2)).mean()),mean_delta=float(selected.delta.mean()))
    elif assay=='expanded':
        for endpoint in ENDPOINTS:
            if not np.isfinite(pool[endpoint]).all():raise ValueError('Invalid released endpoint')
            result['selected_mean_'+endpoint]=float(selected[endpoint].mean())
            result['gain_over_pool_'+endpoint]=float(selected[endpoint].mean()-pool[endpoint].mean())
            if 'source_'+endpoint in pool:
                if pool['source_'+endpoint].nunique()!=1:raise ValueError('Mixed source outcomes')
                result['change_from_source_'+endpoint]=float(selected[endpoint].mean()-pool['source_'+endpoint].iloc[0])
    else:raise ValueError('Unknown assay')
    return result


def paired_contrasts(metrics,pairs):
    """One value per declared method and unit; callers bind seed/endpoint first."""
    if metrics.duplicated(['method','unit_id']).any():raise ValueError('Duplicate paired observations')
    result=[]
    for first,second in pairs:
        a=metrics[metrics.method.eq(first)].set_index('unit_id').value
        b=metrics[metrics.method.eq(second)].set_index('unit_id').value
        if not len(a) or set(a.index)!=set(b.index):raise ValueError('Missing paired observation')
        for unit in sorted(a.index):
            result.append(dict(first=first,second=second,unit_id=unit,difference=float(a.loc[unit]-b.loc[unit])))
    return pd.DataFrame(result)
