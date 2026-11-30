"""Inspect the first-edit rates for the measured TrpB parent AEAA on CPU."""
from pathlib import Path
import numpy as np
import torch
from proselector.trpb.model import Editor

root = Path(__file__).resolve().parents[1]
alphabet = 'ACDEFGHIKLMNPQRSTVWY'
checkpoint = torch.load(root / 'weights/trpb/flow_43.pt', map_location='cpu', weights_only=True)
model = Editor(checkpoint['arm']).eval()
model.load_state_dict(checkpoint['model'])
features = torch.from_numpy(np.load(root / 'examples/trpb_aeaa_features.npy')).view(torch.bfloat16)[None]
source = torch.tensor([[alphabet.index(aa) for aa in 'AEAA']])
with torch.inference_mode():
    out = model(features, features, source, source, torch.zeros(1), torch.ones(1))
assert out['legal'].sum().item() == 76
print('AEAA, requested growth class 1, time 0')
print(f'Total edit rate: {out["total"].item():.5f}')
for rate, action in zip(*out['r'][0].topk(5)):
    site, aa = divmod(action.item(), 20)
    print(f'{"AEAA"[site]}{(183,184,227,228)[site]}{alphabet[aa]}  {rate.item():.5f}')
