"""Outcome-free architecture and mathematical prototype; no real-data runner."""
from collections import Counter,defaultdict
from itertools import combinations
import hashlib
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAINING={'known_support','training','higher_training'}


def make_pairs(allocation):
    rows=sorted((r for r in allocation['ledger'] if r['role'] in TRAINING),key=lambda r:r['row'])
    lookup={frozenset(map(tuple,r['mutations'])):r for r in rows}
    if len(lookup)!=len(rows):raise ValueError('duplicate training mutation identity')
    pairs=[];bridges=set();incoming=defaultdict(list)
    for target in rows:
        muts=tuple(map(tuple,target['mutations']))
        for d in range(1,min(3,len(muts))+1):
            for added in combinations(muts,d):
                sourcekey=frozenset(muts)-set(added)
                if sourcekey not in lookup:continue
                source=lookup[sourcekey];pair=(source['row'],target['row'],d)
                pairs.append(pair);incoming[target['row']].append(d)
                for k in range(d+1):
                    for part in combinations(added,k):bridges.add(sourcekey|set(part))
    pairs.sort()
    all_rows={frozenset(map(tuple,r['mutations'])):r for r in allocation['ledger']}
    roles=Counter(all_rows[b]['role'] if b in all_rows else 'unmeasured' for b in bridges)
    if set(roles)-TRAINING-{'unmeasured'}:raise ValueError('held-out bridge identity')
    report={'training_rows':len(rows),'pair_count':len(pairs),'distance_counts':dict(Counter(d for s,t,d in pairs)),
            'distinct_sources':len({s for s,t,d in pairs}),'distinct_targets':len(incoming),
            'bridge_identities':len(bridges),'bridge_roles':dict(roles),
            'sampler_mean_distance':float(np.mean([np.mean(incoming[t]) for t in sorted(incoming)])),
            'pair_ids_sha256':hashlib.sha256(json.dumps(pairs,separators=(',',':')).encode()).hexdigest()}
    return pairs,report


def bridge(source,target,t,generator=None):
    present=(target[:,:,None]==source[:,None,:]).any(2)
    reveal=torch.rand(target.shape,device=target.device,generator=generator)<t[:,None]
    return torch.where(present|reveal,target,torch.zeros_like(target))


def legal_mask(source_positions,current_positions,query_positions):
    occupied=(query_positions[None,:,None]==current_positions[:,None,:]).any(2)
    added=(current_positions!=0).sum(1)-(source_positions!=0).sum(1)
    total=(current_positions!=0).sum(1)
    return ~occupied&(added<3)[:,None]&(total<15)[:,None]


def auxiliary_loss(arm,logits,stop,legal,remaining,normalization):
    if torch.any((remaining>0)&~legal):raise ValueError('target edit excluded from legal actions')
    if normalization<=0:raise ValueError('positive fixed normalization required')
    if arm=='flow':
        term=torch.sigmoid(logits)-remaining*F.logsigmoid(logits)
        return torch.where(legal,term,0.).sum(1).mean()/normalization
    if arm=='denoise':
        term=F.binary_cross_entropy_with_logits(logits,remaining,reduction='none')
        return torch.where(legal,term,0.).sum(1).mean()/normalization
    if arm=='next_edit':
        cat=torch.cat((logits.masked_fill(~legal,-torch.inf),stop[:,None]),1)
        n=remaining.sum(1,keepdim=True)
        truth=torch.cat((remaining/n.clamp_min(1),(n==0).to(remaining.dtype)),1)
        logp=F.log_softmax(cat,1)
        return -torch.where(truth>0,truth*logp,0.).sum(1).mean()
    raise ValueError('unknown auxiliary')


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.LayerNorm(64);self.n2=nn.LayerNorm(64)
        self.attn=nn.MultiheadAttention(64,4,batch_first=True,dropout=0.)
        self.ff=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
        self.film=nn.Linear(64,128)

    def forward(self,h,c,padding):
        scale,shift=self.film(c).chunk(2,dim=-1)
        z=self.n1(h)*(1+.1*torch.tanh(scale[:,None]))+.1*shift[:,None]
        h=h+self.attn(z,z,z,key_padding_mask=padding,need_weights=False)[0]
        return h+self.ff(self.n2(h))


class Editor(nn.Module):
    def __init__(self,positions,amino_acids,single_features):
        super().__init__()
        if positions.ndim!=1 or amino_acids.shape!=positions.shape or single_features.shape!=(len(positions),2):
            raise ValueError('vocabulary shape')
        self.register_buffer('positions',torch.cat((torch.zeros(1,dtype=torch.long),positions)))
        self.register_buffer('amino_acids',torch.cat((torch.zeros(1,dtype=torch.long),amino_acids)))
        self.register_buffer('single_features',torch.cat((torch.zeros(1,2),single_features)))
        self.position=nn.Embedding(291,64);self.amino=nn.Embedding(21,64)
        self.single=nn.Linear(2,64,bias=False)
        self.condition=nn.Sequential(nn.Linear(69,64),nn.SiLU(),nn.Linear(64,64))
        self.blocks=nn.ModuleList([Block(),Block()]);self.norm=nn.LayerNorm(64)
        self.query_attn=nn.MultiheadAttention(64,4,batch_first=True,dropout=0.)
        self.query_norm=nn.LayerNorm(64);self.action=nn.Linear(64,1);self.stop=nn.Linear(64,1)
        self.functional=nn.Linear(64,1)
        nn.init.zeros_(self.functional.weight);nn.init.zeros_(self.functional.bias)
        nn.init.constant_(self.action.bias,-math.log(max(2,len(positions))-1))

    def embed(self,ids):
        return self.position(self.positions[ids])+self.amino(self.amino_acids[ids])+self.single(self.single_features[ids])

    def encode(self,ids,c=None):
        if ids.ndim!=2 or ids.shape[1]>16 or torch.any(ids[:,0]!=0):raise ValueError('CLS/padding format')
        padding=ids==0;padding=padding.clone();padding[:,0]=False
        h=self.embed(ids)
        if c is None:c=torch.zeros(len(ids),64,device=ids.device,dtype=h.dtype)
        for block in self.blocks:h=block(h,c,padding)
        return self.norm(h),padding

    def predict(self,target):
        h,_=self.encode(target)
        return self.functional(h[:,0]).squeeze(-1)

    def auxiliary(self,source,current,values,t):
        hs,_=self.encode(source)
        c=self.condition(torch.cat((hs[:,0],values,t[:,None],torch.sin(math.pi*t)[:,None],torch.cos(math.pi*t)[:,None]),1))
        h,padding=self.encode(current,c)
        q=self.embed(torch.arange(1,len(self.positions),device=current.device))[None].expand(len(current),-1,-1)
        q=q+self.query_attn(q,h,h,key_padding_mask=padding,need_weights=False)[0]
        return self.action(self.query_norm(q)).squeeze(-1),self.stop(h[:,0]).squeeze(-1)


def synthetic_batch(model,n,seed):
    """Invented sequences/values for tests and timing; no source data or outcomes."""
    rng=np.random.default_rng(seed);positions=model.positions.detach().cpu().numpy()
    if len(set(positions[1:]))<4:raise ValueError('synthetic batch needs four positions')
    source=np.zeros((n,16),dtype=np.int64);target=source.copy()
    for i in range(n):
        choices=[];occupied=set()
        for token in rng.permutation(np.arange(1,len(positions))):
            if positions[token] in occupied:continue
            choices.append(int(token));occupied.add(positions[token])
            if len(choices)==min(5,len(set(positions[1:]))):break
        k=int(rng.integers(0,2));d=int(rng.integers(1,4))
        source[i,1:k+1]=choices[:k];target[i,1:k+d+1]=choices[:k+d]
    device=model.positions.device
    s=torch.tensor(source,device=device);y=torch.tensor(target,device=device)
    t=torch.tensor(rng.uniform(size=n),dtype=torch.float32,device=device)
    g=torch.Generator(device=device).manual_seed(seed)
    x=bridge(s,y,t,g)
    ids=torch.arange(1,len(positions),device=device)[None,:,None]
    remaining=((ids==y[:,None,:]).any(2)&~(ids==x[:,None,:]).any(2)).float()
    return {'source':s,'target':y,'current':x,'t':t,'remaining':remaining,
            'legal':legal_mask(model.positions[s],model.positions[x],model.positions[1:]),
            'values':torch.tensor(rng.normal(size=(n,2)),dtype=torch.float32,device=device),
            'regression_y':torch.tensor(rng.normal(size=n),dtype=torch.float32,device=device)}
