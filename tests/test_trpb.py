import numpy as np
import torch


def test_probability_path_obeys_forward_equation_and_rate_conservation():
    from proselector.trpb.objectives import toy_path
    t=.37;p,Q=toy_path(t)
    derivative=np.array([-2*(1-t),1-2*t,1-2*t,2*t])
    assert np.allclose(p,[(1-t)**2,t*(1-t),t*(1-t),t*t])
    assert np.allclose(Q.sum(1),0) and np.allclose(p@Q,derivative)
    assert np.allclose(toy_path(0)[0],[1,0,0,0])


def test_rate_loss_has_conditional_mean_optimum_and_absorbing_zero():
    from proselector.trpb.objectives import rate_loss
    log_r=torch.tensor([[np.log(.25),np.log(.75)]],dtype=torch.double,requires_grad=True)
    teacher=torch.tensor([[.25,.75]],dtype=torch.double)
    loss=rate_loss(log_r,teacher,torch.ones_like(log_r,dtype=torch.bool))
    grad=torch.autograd.grad(loss,log_r)[0]
    assert torch.allclose(grad,torch.zeros_like(grad),atol=1e-12)
    assert rate_loss(log_r,torch.zeros_like(teacher),torch.zeros_like(log_r,dtype=torch.bool)).item()==0


def test_interpolation_is_only_real_target_subsets():
    from proselector.trpb.objectives import interpolate
    src=torch.tensor([[0,0,0,0]]*10000);dst=torch.tensor([[1,2,0,0]]*10000)
    rng=torch.Generator().manual_seed(17)
    t=torch.rand(10000,generator=rng)
    current,remaining=interpolate(src,dst,t,rng)
    assert ((current==src)|(current==dst)).all()
    counts=(current!=src).sum(1).bincount(minlength=3)/10000
    assert torch.max(torch.abs(counts-1/3))<.02
    assert torch.equal(remaining.sum((1,2)),(current!=dst).sum(1))


def test_both_models_share_capacity_and_enforce_budget_and_no_reedit():
    from proselector.trpb.model import Editor
    torch.manual_seed(17);flow=Editor('flow')
    torch.manual_seed(17);ar=Editor('ar')
    assert sum(p.numel() for p in flow.parameters())==sum(p.numel() for p in ar.parameters())
    source=torch.zeros((3,4),dtype=torch.long);current=source.clone()
    current[1,0]=1;current[2,:2]=1
    feats=torch.randn(3,5,480)
    out=flow(feats,feats,source,current,torch.tensor([.2,.5,.9]),torch.ones(3))
    assert out['legal'].sum(1).tolist()==[76,57,0]
    assert not out['legal'][1,:20].any()
    assert (out['total']<=torch.tensor([2.,1.,0.])).all()
    total=out['r'].sum(1);assert torch.allclose(total,out['total'],atol=1e-6)
    a=ar(feats,feats,source,current,torch.tensor([.2,.5,.9]),torch.ones(3))
    assert torch.allclose(a['edit_probs'].sum(1)+a['stop'],torch.ones(3),atol=1e-6)
    assert a['stop'][2]==1


def test_ar_loss_is_next_edit_cross_entropy_with_terminal_stop():
    from proselector.trpb.objectives import ar_loss
    teacher=torch.tensor([[1.,1.],[0.,0.]])
    logp=torch.log(torch.tensor([[.2,.3],[.2,.3]]))
    logstop=torch.log(torch.tensor([.5,.5]))
    actual=ar_loss(logp,logstop,teacher)
    assert np.isclose(actual.item(),(-.5*np.log(.2)-.5*np.log(.3)-np.log(.5))/2)


def test_uniform_prefix_importance_weight_recovers_whole_path_nll():
    from proselector.trpb.objectives import ar_loss
    # Both prefixes of one one-edit path; average over prefixes needs factor two.
    teacher=torch.tensor([[1.],[0.]])
    loss=ar_loss(torch.log(torch.tensor([[.25],[.25]])),torch.log(torch.tensor([.75,.75])),teacher,path_weights=torch.tensor([2.,2.]))
    assert np.isclose(loss.item(),-np.log(.25)-np.log(.75))
