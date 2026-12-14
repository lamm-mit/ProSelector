"""Direct endpoint classifiers with label-free neutral-conditioned encoders."""
import torch
from torch import nn
from .model import BindingSubstitutionFlow


def encode_neutral(model,tokens,times):
    times=torch.as_tensor(times,device=tokens.device,dtype=torch.float32).reshape(-1).expand(len(tokens))
    if not torch.isfinite(times).all() or ((times<0)|(times>=1)).any():
        raise ValueError('Invalid time')
    if any(b.condition is not None for b in model.blocks):raise RuntimeError('Concurrent encoder use')
    condition=model.condition_encoder(torch.stack([times,torch.zeros_like(times),torch.zeros_like(times)],1))
    try:
        for block in model.blocks:block.condition=condition
        return model.esm(tokens,attention_mask=torch.ones_like(tokens),return_dict=True).last_hidden_state
    finally:
        for block in model.blocks:block.condition=None


def pair_features(source_hidden,target_hidden,changed_mask):
    if source_hidden.ndim!=3 or source_hidden.shape[1]!=58 or target_hidden.shape!=source_hidden.shape:
        raise ValueError('Hidden-state shape')
    if changed_mask.shape!=source_hidden.shape[:2] or changed_mask.dtype!=torch.bool or changed_mask[:,[0,1,57]].any():
        raise ValueError('Invalid changed-site mask')
    counts=changed_mask.sum(1)
    if (counts==0).any():raise ValueError('Empty edit set')
    delta=((target_hidden-source_hidden)*changed_mask[:,:,None]).sum(1)/counts[:,None]
    return torch.cat([source_hidden[:,2:57].mean(1),target_hidden[:,2:57].mean(1),delta],1)


class EndpointBase(BindingSubstitutionFlow):
    def __init__(self,flow):
        nn.Module.__init__(self)
        self.config=flow.config
        self.esm=flow.esm
        self.condition_encoder=flow.condition_encoder
        self._original_ids=flow._original_ids
        self.register_buffer('aa_ids',flow.aa_ids.clone())
        self.register_buffer('reference_tokens',flow.reference_tokens.clone())

    def encoded_pair(self,source_tokens,target_tokens,times):
        if source_tokens.shape!=target_tokens.shape or source_tokens.shape[1]!=58:
            raise ValueError('Endpoint token shape')
        times=torch.as_tensor(times,device=source_tokens.device,dtype=torch.float32).reshape(-1).expand(len(source_tokens))
        h=encode_neutral(self,torch.cat([source_tokens,target_tokens]),torch.cat([times,times]))
        return h[:len(source_tokens)],h[len(source_tokens):]


class EndpointPair(EndpointBase):
    def __init__(self,flow):
        super().__init__(flow)
        self.head=nn.Sequential(nn.Linear(3*self.config.hidden_size,128),nn.GELU(),nn.Linear(128,1))

    def forward(self,source_tokens,target_tokens,times):
        hx,hy=self.encoded_pair(source_tokens,target_tokens,times)
        return self.head(pair_features(hx,hy,source_tokens!=target_tokens)).squeeze(-1)


class EndpointPotential(EndpointBase):
    def __init__(self,flow):
        super().__init__(flow)
        self.head=nn.Sequential(nn.Linear(self.config.hidden_size,128),nn.GELU(),nn.Linear(128,1))
        self.pair_bias=nn.Parameter(torch.zeros(()))

    def forward(self,source_tokens,target_tokens,times):
        hx,hy=self.encoded_pair(source_tokens,target_tokens,times)
        return (self.head(hy[:,2:57].mean(1))-self.head(hx[:,2:57].mean(1))).squeeze(-1)+self.pair_bias
