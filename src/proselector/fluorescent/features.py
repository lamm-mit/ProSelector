"""Extract numbered-site and residue-mean ESM features."""
import torch

def pool_hidden(hidden,positions,sequence_length):
    if hidden.ndim!=3 or hidden.shape[1]!=sequence_length+2:
        raise ValueError('ESM residue indexing requires exactly BOS and EOS')
    if not all(1<=p<=sequence_length for p in positions):
        raise ValueError('invalid residue position')
    return torch.cat([hidden[:,positions],hidden[:,1:-1].mean(1)[:,None]],dim=1)
