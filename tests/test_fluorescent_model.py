import numpy as np
import pytest
import torch


def api():
    from proselector.fluorescent import model
    return model


def batch():
    torch.manual_seed(43)
    source=torch.zeros((4,13),dtype=torch.long)
    current=source.clone();current[1,0]=1;current[2,:2]=1;current[3,:3]=1
    return torch.randn(4,14,480),torch.randn(4,14,480),source,current


@pytest.mark.parametrize('arm',['flow','ar'])
def test_binary_actions_obey_budget_and_never_revisit(arm):
    sf,cf,s,c=batch()
    m=api().Editor(arm,3)
    o=m(sf,cf,s,c,torch.ones(4)*.5,torch.ones(4))
    legal=o['legal'].reshape(4,13,2)
    assert not legal[:,:,0].any()
    assert legal.sum(2).sum(1).tolist()==[13,12,11,0]
    probs=o['r'] if arm=='flow' else o['edit_probs']
    assert torch.isfinite(probs).all()
    assert torch.all(probs[~o['legal']]==0)
    if arm=='flow': torch.testing.assert_close(probs.sum(1),o['total'])
    else: torch.testing.assert_close(probs.sum(1)+o['stop'],torch.ones(4))


def test_flow_and_ar_initializations_match():
    torch.manual_seed(71);a=api().Editor('flow',4)
    torch.manual_seed(71);b=api().Editor('ar',4)
    for name,p in a.state_dict().items(): torch.testing.assert_close(p,b.state_dict()[name],rtol=0,atol=0)


def test_encoding_round_trip_all_genotypes():
    code=torch.arange(8192)
    torch.testing.assert_close(api().codes(api().bits(code)),code)


def test_binary_interpolation_and_loss_match_original_twenty_allele_objective():
    from proselector.trpb.objectives import interpolate as old_interpolate, rate_loss, ar_loss
    s=torch.zeros((5,13),dtype=torch.long);target=s.clone();target[:,:3]=1
    t=torch.tensor([0.,.2,.5,.8,1.])
    r1=torch.Generator().manual_seed(43);r2=torch.Generator().manual_seed(43)
    c,rem=api().interpolate(s,target,t,r1)
    old_c,old_rem=old_interpolate(s,target,t,r2)
    torch.testing.assert_close(c,old_c)
    torch.testing.assert_close(rem,old_rem[:,:,:2])
    sf=torch.randn(5,14,480);cf=torch.randn(5,14,480)
    for arm in ['flow','ar']:
        m=api().Editor(arm,3);o=m(sf,cf,s,c,t,torch.ones(5))
        loss=rate_loss(o['log_r'],rem,o['legal']) if arm=='flow' else ar_loss(o['log_edit'],o['log_stop'],rem,torch.ones(5)*4)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_feature_pooling_excludes_special_tokens_and_selects_numbered_sites():
    from proselector.fluorescent.features import pool_hidden
    hidden=torch.arange(7,dtype=torch.float32)[None,:,None]
    actual=pool_hidden(hidden,[1,3,5],5)
    torch.testing.assert_close(actual.flatten(),torch.tensor([1.,3.,5.,3.]))
