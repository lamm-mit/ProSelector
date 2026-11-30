"""Frozen ESM with live-autograd internal conditioning and substitution CTMC rates."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


def legal_edits(reference,source,current,aa_ids):
    if source.ndim!=2 or current.shape!=source.shape or reference.shape!=(source.shape[1],) or source.shape[1]!=58:
        raise ValueError('expected full 56-residue reference with BOS/EOS')
    if not torch.equal(source[:,[0,1,57]],reference[[0,1,57]].expand(len(source),3)):
        raise ValueError('immutable boundary/initial methionine changed')
    aa_ids=torch.as_tensor(aa_ids,device=source.device,dtype=torch.long)
    if not torch.isin(source[:,1:57],aa_ids).all():
        raise ValueError('noncanonical source residue')
    mismatch=source!=reference[None,:]
    if not mismatch.sum(dim=1).eq(1).all():
        raise ValueError('source must be a measured-form single mutant')
    changed=current!=source
    if (changed.sum(dim=1)>1).any() or not torch.isin(current[:,1:57],aa_ids).all():
        raise ValueError('current state outside one-jump space')
    protected=mismatch.clone(); protected[:,[0,1,57]]=True
    if (changed&protected).any():
        raise ValueError('illegal transition at protected position')
    mask=(~protected)[:,:,None] & (source[:,:,None]!=aa_ids[None,None,:])
    mask=mask & (~changed.any(dim=1))[:,None,None]
    return mask


class Adapter(nn.Module):
    def __init__(self,hidden,bottleneck):
        super().__init__()
        self.down=nn.Linear(hidden,bottleneck); self.up=nn.Linear(bottleneck,hidden)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self,x):
        return self.up(F.gelu(self.down(x)))


class ConditionedBlock(nn.Module):
    def __init__(self,original,hidden,bottleneck):
        super().__init__()
        if original.is_decoder or original.add_cross_attention or original.chunk_size_feed_forward:
            raise ValueError('only bidirectional non-chunked ESM supported')
        self.original=original
        self.attn_mod=nn.Linear(64,2*hidden); self.ff_mod=nn.Linear(64,2*hidden)
        self.attn_adapter=Adapter(hidden,bottleneck); self.ff_adapter=Adapter(hidden,bottleneck)
        for p in [self.attn_mod,self.ff_mod]:
            nn.init.zeros_(p.weight); nn.init.zeros_(p.bias)
        self.condition=None

    def modulate(self,x,projection):
        if self.condition is None:
            raise RuntimeError('missing internal condition')
        gamma,beta=projection(self.condition).chunk(2,dim=-1)
        return x*(1+gamma[:,None,:])+beta[:,None,:]

    def forward(self,hidden_states,attention_mask=None,head_mask=None,encoder_hidden_states=None,
                encoder_attention_mask=None,past_key_value=None,output_attentions=False):
        if encoder_hidden_states is not None or past_key_value is not None:
            raise ValueError('decoder/cached path unsupported')
        original=self.original
        normalized=self.modulate(original.attention.LayerNorm(hidden_states),self.attn_mod)
        attention=original.attention.self(normalized,attention_mask,head_mask,output_attentions=output_attentions)
        x=original.attention.output(attention[0],hidden_states)
        x=x+self.attn_adapter(x)
        normalized=self.modulate(original.LayerNorm(x),self.ff_mod)
        x=original.output(original.intermediate(normalized),x)
        x=x+self.ff_adapter(x)
        return (x,)+attention[1:]


class BindingSubstitutionFlow(nn.Module):
    def __init__(self,pretrained,aa_ids,reference_tokens,bottleneck=64):
        super().__init__()
        self.config=copy.deepcopy(pretrained.config)
        self.esm=pretrained.esm
        self.esm.requires_grad_(False); self.esm.eval()
        self._original_ids={id(p) for p in self.esm.parameters()}
        hidden=self.config.hidden_size
        self.condition_encoder=nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.esm.encoder.layer=nn.ModuleList([ConditionedBlock(b,hidden,bottleneck) for b in self.esm.encoder.layer])
        self.sub_tokens=copy.deepcopy(pretrained.lm_head); self.sub_tokens.requires_grad_(True)
        self.site_rate=nn.Linear(hidden,1)
        nn.init.zeros_(self.site_rate.weight)
        nn.init.constant_(self.site_rate.bias,math.log(math.expm1(1/54)))
        self.register_buffer('aa_ids',torch.as_tensor(aa_ids,dtype=torch.long))
        self.register_buffer('reference_tokens',torch.as_tensor(reference_tokens,dtype=torch.long).clone())
        if len(set(aa_ids))!=20 or self.reference_tokens.shape!=(58,):
            raise ValueError('invalid amino acid vocabulary/reference')

    @property
    def blocks(self):
        return self.esm.encoder.layer

    def original_named_parameters(self):
        return [(n,p) for n,p in self.named_parameters() if id(p) in self._original_ids]

    def train(self,mode=True):
        super().train(mode)
        self.esm.eval()
        for b in self.blocks:
            for m in [b.attn_mod,b.ff_mod,b.attn_adapter,b.ff_adapter]:
                m.train(mode)
        return self

    def trainable_state(self):
        names={n for n,p in self.named_parameters() if p.requires_grad}|{'aa_ids','reference_tokens'}
        return {n:v.detach().cpu().clone() for n,v in self.state_dict().items() if n in names}

    def load_trainable_state(self,state):
        expected=self.trainable_state()
        if expected.keys()!=state.keys() or any(expected[n].shape!=v.shape or expected[n].dtype!=v.dtype for n,v in state.items()):
            raise ValueError('checkpoint keys/shapes/dtypes mismatch')
        for n in ('aa_ids','reference_tokens'):
            if not torch.equal(state[n],expected[n]):
                raise ValueError('checkpoint vocabulary/reference mismatch')
        self.load_state_dict(state,strict=False)

    def forward(self,source_tokens,*,t,requested_delta_z,condition_present):
        if self.esm.encoder.gradient_checkpointing:
            raise ValueError('gradient checkpointing unsupported with explicit block condition')
        source=source_tokens
        batch=len(source); device=source.device
        time=torch.as_tensor(t,device=device,dtype=torch.float32).reshape(-1).expand(batch)
        delta=torch.as_tensor(requested_delta_z,device=device,dtype=torch.float32).reshape(-1).expand(batch)
        present=torch.as_tensor(condition_present,device=device,dtype=torch.bool).reshape(-1).expand(batch)
        if not torch.isfinite(time).all() or not torch.isfinite(delta).all() or ((time<0)|(time>=1)).any():
            raise ValueError('invalid time or condition')
        legal=legal_edits(self.reference_tokens,source,source,self.aa_ids)
        condition=self.condition_encoder(torch.stack([time,torch.where(present,delta,0.),present.float()],dim=1))
        if any(b.condition is not None for b in self.blocks):
            raise RuntimeError('concurrent/reentrant execution unsupported')
        try:
            for b in self.blocks:
                b.condition=condition
            hidden=self.esm(source,attention_mask=torch.ones_like(source),return_dict=True).last_hidden_state
        finally:
            for b in self.blocks:
                b.condition=None
        raw=self.site_rate(hidden).squeeze(-1).float()
        # Stable log-softplus including the far-negative tail.
        log_rate=torch.where(raw<-20,raw,F.softplus(raw).clamp_min(torch.finfo(raw.dtype).tiny).log())
        logits=self.sub_tokens(hidden).float().index_select(-1,self.aa_ids)
        # Normalize only destinations; protected sites are masked after softmax
        # to avoid all-minus-infinity rows in backward.
        same=source[:,:,None]==self.aa_ids[None,None,:]
        log_token=F.log_softmax(logits.masked_fill(same,-torch.inf),dim=-1)
        log_h=(log_rate[:,:,None]+log_token).masked_fill(~legal,-torch.inf)
        return dict(log_h=log_h.flatten(1),legal_mask=legal,hidden_states=hidden)
