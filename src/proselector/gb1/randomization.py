"""Replace all pretrained backbone and readout tensors for matched controls."""
import torch

def replace_pretrained_weights(model,random_model):
    state=random_model.state_dict()
    with torch.no_grad():
        for name,p in model.original_named_parameters():
            replacement=state[name.replace('.original.','.')]
            if replacement.shape!=p.shape:raise ValueError('Backbone architecture mismatch')
            p.copy_(replacement.to(p.device))
        model.sub_tokens.load_state_dict(random_model.lm_head.state_dict())
    for name,p in model.original_named_parameters():
        if not torch.equal(p.detach().cpu(),state[name.replace('.original.','.')].cpu()):
            raise ValueError('Incomplete random backbone replacement')
    for name,p in model.sub_tokens.state_dict().items():
        if not torch.equal(p.detach().cpu(),random_model.lm_head.state_dict()[name].cpu()):
            raise ValueError('Pretrained readout leaked into random arm')
