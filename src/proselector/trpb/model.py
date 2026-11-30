"""Matched four-site editors over frozen, label-free ESM-2 representations."""
import torch
from torch import nn
from torch.nn import functional as F


class Editor(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ['flow','ar']:raise ValueError('Unknown arm')
        self.arm=arm
        self.source_embedding=nn.Embedding(20,32);self.current_embedding=nn.Embedding(20,32)
        self.projection=nn.Linear(1984,128);self.site=nn.Embedding(4,128)
        self.condition=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,128))
        self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,256,dropout=0.,activation='gelu',batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(128);self.actions=nn.Linear(128,20);self.gate=nn.Linear(128,1)

    def forward(self,source_features,current_features,source,current,t,condition):
        changed=current!=source;m=changed.sum(1);budget=(2-m).clamp_min(0)
        t=t.float() if self.arm=='flow' else torch.zeros_like(t,dtype=torch.float32)
        c=torch.stack([t,m.float()/2,condition.float(),torch.ones_like(t)],dim=1)
        features=torch.cat([source_features[:,:4].float(),current_features[:,:4].float(),
            source_features[:,4:5].expand(-1,4,-1).float(),current_features[:,4:5].expand(-1,4,-1).float(),
            self.source_embedding(source),self.current_embedding(current)],dim=-1)
        h=self.projection(features)+self.site.weight[None]+self.condition(c)[:,None]
        h=self.norm(self.blocks(h));logits=self.actions(h).float().flatten(1);gate=self.gate(h.mean(1)).float().squeeze(1)
        legal=((~changed)[:,:,None]&(torch.arange(20,device=source.device)[None,None,:]!=source[:,:,None])&(budget>0)[:,None,None]).flatten(1)
        safe=legal.clone();safe[budget==0,0]=True
        logcat=F.log_softmax(logits.masked_fill(~safe,-torch.inf),dim=1)
        if self.arm=='flow':
            logtotal=budget.clamp_min(1).float().log()+F.logsigmoid(gate)
            logr=(logcat+logtotal[:,None]).masked_fill(~legal,-torch.inf)
            total=budget*torch.sigmoid(gate)
            return dict(log_r=logr,r=logr.exp(),total=total,legal=legal,logcat=logcat)
        logstop=torch.where(budget>0,F.logsigmoid(gate),torch.zeros_like(gate))
        logedit=(logcat+F.logsigmoid(-gate)[:,None]).masked_fill(~legal,-torch.inf)
        return dict(log_edit=logedit,edit_probs=logedit.exp(),log_stop=logstop,stop=logstop.exp(),legal=legal,logcat=logcat)
