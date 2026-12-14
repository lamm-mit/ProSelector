import numpy as np


def api():
    from proselector.fluorescent import baselines
    return baselines


def test_parity_features_have_correct_terms_and_orthogonality():
    x,masks=api().design_matrix(np.arange(16),2,n_sites=4)
    assert x.shape==(16,10)
    assert len(set(masks))==10
    np.testing.assert_allclose(x.T@x,16*np.eye(10))
    j=masks.index(0b0011)
    assert x[:,j].tolist()==[(-1)**(i&3).bit_count() for i in range(16)]


def test_weighted_ridge_matches_augmented_least_squares_with_free_intercept():
    rng=np.random.default_rng(13)
    x=rng.normal(size=(20,5));y=rng.normal(size=20)+100
    w=np.arange(20,dtype=float);alpha=3.
    fit=api().fit_ridge(x,y,w,alpha)
    w=w/(w[w>0].mean())
    augmented=np.column_stack([np.ones(len(x)),x])*np.sqrt(w[:,None])
    penalty=np.column_stack([np.zeros(5),np.sqrt(alpha)*np.eye(5)])
    expected=np.linalg.lstsq(np.vstack([augmented,penalty]),np.r_[y*np.sqrt(w),np.zeros(5)],rcond=None)[0]
    np.testing.assert_allclose(fit['coef'],expected[1:],atol=1e-12)
    np.testing.assert_allclose(fit['intercept'],expected[0],atol=1e-12)


def test_weight_scale_does_not_change_fit():
    x=np.arange(10)[:,None].astype(float);y=np.arange(10)%3
    a=api().fit_ridge(x,y,np.arange(10),1.)
    b=api().fit_ridge(x,y,np.arange(10)*100,1.)
    np.testing.assert_array_equal(a['coef'],b['coef'])
    assert a['intercept']==b['intercept']
