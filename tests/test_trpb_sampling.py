import math
import numpy as np
import pytest
import torch
from proselector.trpb import sampling as s


def features(codes):return torch.zeros(len(codes),5,480,device=codes.device)


class Teacher:
    def __call__(self,sf,cf,source,current,t,c):
        p=torch.zeros(len(source),80,device=source.device)
        for pos in (0,1):
            aa=(source[:,pos]+1)%20
            p[torch.arange(len(source)),pos*20+aa]=(current[:,pos]==source[:,pos]).float()
        return dict(r=p,total=p.sum(1),edit_probs=p/p.sum(1).clamp_min(1)[:,None],
                    stop=(p.sum(1)==0).float())


def test_uniforms_are_source_keyed_and_match_unsigned_reference():
    sources=torch.tensor([0,158123,8001]);attempt=torch.tensor([0,999,100])
    a=s.uniforms(sources,attempt,7,43,0)
    order=torch.tensor([2,0,1])
    assert torch.equal(a[order],s.uniforms(sources[order],attempt[order],7,43,0))
    assert torch.equal(a[1:2],s.uniforms(sources[1:2],attempt[1:2],7,43,0))
    assert ((a>0)&(a<1)).all()
    assert not torch.equal(a,s.uniforms(sources,attempt,7,43,1))
    keys=(((sources.numpy()[:,None]*1024+attempt.numpy()[:,None])*512+7*3+np.arange(3))
          +43*(1<<42)).astype(np.uint64)
    expected=((hash64(keys)>>np.uint64(11)).astype(np.float64)+.5)/(1<<53)
    expected=np.clip(expected.astype(np.float32),np.finfo(np.float32).eps,1-np.finfo(np.float32).eps)
    np.testing.assert_array_equal(a.numpy(),expected)


def test_sample_prefix_is_identical_across_batch_sizes_and_attempt_caps():
    codes=torch.tensor([1,2,1234,8000,150001]);powers=torch.tensor([8000,400,20,1])
    src=(codes[:,None]//powers)%20
    for arm in ['flow','ar']:
        full=s.sample(Teacher(),features,src,torch.zeros(5,dtype=torch.long),43,0,arm)
        parts=[s.sample(Teacher(),features,src[i:i+1],torch.zeros(1,dtype=torch.long),43,0,arm)['current'] for i in range(5)]
        assert torch.equal(full['current'],torch.cat(parts))
        # Attempt1000 never changes how any earlier trajectory is keyed.
        before=s.uniforms(codes,torch.full((5,),99),3,43,0)
        s.uniforms(codes,torch.full((5,),999),3,43,0)
        assert torch.equal(before,s.uniforms(codes,torch.full((5,),99),3,43,0))


def test_flow_matches_exact_two_edit_path_and_respects_absorption():
    codes=torch.arange(12000);source=(codes[:,None]//torch.tensor([8000,400,20,1]))%20
    r=s.sample(Teacher(),features,source,torch.zeros(len(source),dtype=torch.long),43,0,'flow',horizon=math.log(2))
    n=(r['current']!=source).sum(1)
    assert torch.max(torch.abs(n.bincount(minlength=3)/len(source)-torch.tensor([.25,.5,.25])))<.02
    assert r['valid'].all()


def test_numerical_cap_marks_invalid_and_does_not_reclassify_partial_output():
    class Zero:
        def __call__(self,*args):
            n=len(args[2]);return dict(r=torch.zeros(n,80),total=torch.zeros(n))
    source=torch.zeros(10,4,dtype=torch.long)
    r=s.sample(Zero(),features,source,torch.arange(10),43,0,'flow',horizon=100,cap=1)
    assert not r['valid'].any()


def test_categorical_sampling_never_selects_zero_probability():
    p=torch.tensor([[0.,.2,0.,.8]]).repeat(1000,1)
    u=torch.linspace(.0001,.9999,1000)
    assert set(s.categorical(p,u).tolist())=={1,3}
    with pytest.raises(ValueError):s.categorical(torch.zeros(2,4),torch.ones(2)*.5)

def hash64(values):
    x=np.asarray(values,dtype=np.uint64)+np.uint64(0x9e3779b97f4a7c15)
    x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)
