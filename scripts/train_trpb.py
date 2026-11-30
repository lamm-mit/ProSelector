"""Run one of the fixed TrpB fits using the archived training pairs and label-free cache."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from proselector.trpb.model import Editor
from proselector.trpb.training import update, scheduled_lr

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('features', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arm', choices=['flow', 'ar'], required=True)
    parser.add_argument('--seed', type=int, choices=[43, 71, 101], required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError('The original training recipe requires CUDA')
    hashes = json.loads((ROOT / 'configs/trpb_inputs.json').read_text())
    for path, expected in [(args.pairs, hashes['pairs']), (args.features, hashes['features'])]:
        sha = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(2**20), b''):
                sha.update(chunk)
        if sha.hexdigest() != expected:
            raise ValueError(f'Input checksum mismatch: {path}')
    with np.load(args.pairs) as pairs:
        source = torch.tensor(pairs['source'].astype(np.int64), device='cuda')
        target = torch.tensor(pairs['target'].astype(np.int64), device='cuda')
        label = torch.tensor(pairs['condition'].astype(np.float32), device='cuda')
    packed = np.memmap(args.features, mode='c', dtype=np.uint16, shape=(160000, 5, 480))
    cache = torch.from_numpy(packed).view(torch.bfloat16).to('cuda')
    powers = torch.tensor([8000,400,20,1], device='cuda')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = Editor(args.arm).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    shuffle = np.random.default_rng(args.seed)
    rng = torch.Generator(device='cuda').manual_seed(args.seed + 10000)
    step = 0
    for epoch in range(10):
        order = torch.as_tensor(shuffle.permutation(len(source)), device='cuda')
        for idx in order.split(512):
            for group in optimizer.param_groups:
                group['lr'] = scheduled_lr(step, 44460, .0003)
            batch = {'source': (source[idx,None] // powers) % 20,
                     'target': (target[idx,None] // powers) % 20, 'condition': label[idx]}
            update(model, optimizer, cache, batch, rng, args.arm)
            step += 1
        print(f'Epoch {epoch + 1}/10, update {step}', flush=True)
    assert step == 44460
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        torch.save({'arm': args.arm, 'seed': args.seed, 'model': model.cpu().state_dict()}, f)


if __name__ == '__main__':
    main()
