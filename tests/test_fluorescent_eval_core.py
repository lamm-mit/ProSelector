import numpy as np
import pytest


def api():
    from proselector.fluorescent import eval_core
    return eval_core


def test_empty_slots_count_as_failures_but_do_not_poison_selected_mean():
    y=np.array([np.nan,2.,0.,4.])
    picks=np.array([[[1,-1,-1],[2,3,-1]], [[-1,-1,-1],[-1,-1,-1]]])
    m=api().source_metrics(picks,y,1.)
    np.testing.assert_array_equal(m['hits'],[1.,0.])
    np.testing.assert_array_equal(m['filled'],[1.5,0.])
    assert m['selected_mean'][0]==2.
    assert np.isnan(m['selected_mean'][1])


def test_paired_bootstrap_preserves_parent_weight_with_unequal_group_sizes():
    r=api().paired_contrast(np.array([1.,1.,1.,9.]),np.zeros(4),np.array([0,0,0,1]),draws=200,seed=43)
    assert r['difference']==3.
    assert r['ci_low']<=3<=r['ci_high']
    assert r['groups']==2


def test_attribution_sums_to_full_difference_including_unfilled_slots():
    y=np.array([0,1,1,0,1],float)
    a=np.array([[[1,2,-1]], [[4,-1,-1]]])
    b=np.array([[[1,-1,-1]], [[3,-1,-1]]])
    bins=np.array([0,0,1,1,2])
    result=api().variant_attribution(a,b,y>=1,bins,3)
    assert result.tolist()==[0.,.5,.5]
    ma=api().source_metrics(a,y,1.)['hits'].mean()
    mb=api().source_metrics(b,y,1.)['hits'].mean()
    assert result.sum()==ma-mb


def test_validation_bins_cover_new_test_extremes_without_refitting():
    edges=api().bin_edges(np.array([.1,.2,.3,.4]),bins=2)
    assigned=api().assign_bins(np.array([0.,.25,10.,np.nan]),edges)
    assert assigned[0]==0 and assigned[2]==len(edges)-2 and assigned[3]==-1
    assert edges[0]==-np.inf and edges[-1]==np.inf


def test_constant_x_has_no_slope_and_known_linear_slope_is_recovered():
    g=np.repeat(np.arange(4),3)
    with pytest.raises(ValueError,match='constant'):
        api().slope(np.ones(12),np.arange(12),g,draws=100)
    x=np.arange(12,dtype=float)
    r=api().slope(x,2*x-3,g,draws=100)
    assert r['slope']==pytest.approx(2)
    assert r['ci_low']==pytest.approx(2)
    assert r['ci_high']==pytest.approx(2)
