"""Matched CTMC/AR adapter for thirteen binary substitution sites."""
import torch
from torch import nn
from torch.nn import functional as F


def codes(binary):
    return (binary.long() * (2**torch.arange(12,-1,-1,device=binary.device))).sum(-1)


def bits(code):
    return (code.long()[:,None] >> torch.arange(12,-1,-1,device=code.device)) & 1


def interpolate(source,target,t,generator=None):
    reveal=torch.rand(source.shape,device=source.device,generator=generator)<t[:,None]
    current=torch.where(reveal,target,source)
    remaining=torch.zeros((*source.shape,2),device=source.device,dtype=torch.float32)
    remaining.scatter_(2,target[:,:,None],(current!=target).float()[:,:,None])
    return current,remaining


class Editor(nn.Module):
    def __init__(self,arm,max_budget=2):
        super().__init__()
        if arm not in ['flow','ar'] or max_budget not in [2,3,4]:
            raise ValueError('invalid arm or substitution budget')
        self.arm,self.max_budget=arm,max_budget
        self.source_embedding=nn.Embedding(2,32)
        self.current_embedding=nn.Embedding(2,32)
        self.projection=nn.Linear(1984,128)
        self.site=nn.Embedding(13,128)
        self.condition=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,128))
        layer=nn.TransformerEncoderLayer(128,4,256,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.blocks=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(128)
        self.actions=nn.Linear(128,2)
        self.gate=nn.Linear(128,1)

    def forward(self,source_features,current_features,source,current,t,condition):
        changed=current!=source
        m=changed.sum(1)
        budget=(self.max_budget-m).clamp_min(0)
        t=t.float() if self.arm=='flow' else torch.zeros_like(t,dtype=torch.float32)
        c=torch.stack([t,m.float()/self.max_budget,condition.float(),torch.ones_like(t)],dim=1)
        features=torch.cat([source_features[:,:13].float(),current_features[:,:13].float(),
                            source_features[:,13:14].expand(-1,13,-1).float(),
                            current_features[:,13:14].expand(-1,13,-1).float(),
                            self.source_embedding(source),self.current_embedding(current)],dim=-1)
        h=self.projection(features)+self.site.weight[None]+self.condition(c)[:,None]
        h=self.norm(self.blocks(h))
        logits=self.actions(h).float().flatten(1)
        gate=self.gate(h.mean(1)).float().squeeze(1)
        legal=((~changed)[:,:,None] &
               (torch.arange(2,device=source.device)[None,None,:]!=source[:,:,None]) &
               (budget>0)[:,None,None]).flatten(1)
        safe=legal.clone();safe[budget==0,0]=True
        logcat=F.log_softmax(logits.masked_fill(~safe,-torch.inf),dim=1)
        if self.arm=='flow':
            logtotal=budget.clamp_min(1).float().log()+F.logsigmoid(gate)
            logr=(logcat+logtotal[:,None]).masked_fill(~legal,-torch.inf)
            return dict(log_r=logr,r=logr.exp(),total=budget*torch.sigmoid(gate),legal=legal,logcat=logcat)
        logstop=torch.where(budget>0,F.logsigmoid(gate),torch.zeros_like(gate))
        logedit=(logcat+F.logsigmoid(-gate)[:,None]).masked_fill(~legal,-torch.inf)
        return dict(log_edit=logedit,edit_probs=logedit.exp(),log_stop=logstop,
                    stop=logstop.exp(),legal=legal,logcat=logcat)
