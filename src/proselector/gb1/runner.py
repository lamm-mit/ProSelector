"""Portable fixed-budget training and outcome-free candidate scoring."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .config import AA, WT, MODEL, REVISION
from .model import BindingSubstitutionFlow
from .endpoint_models import EndpointPair, EndpointPotential
from .training import epoch_schedule, optimizer_step


def build_model(objective, seed, backbone="pretrained", device="cpu", model_path=None):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    if objective not in ("flow", "ar", "pair", "potential"):
        raise ValueError("Unknown objective")
    if backbone not in ("pretrained", "random") or (backbone == "random" and objective == "potential"):
        raise ValueError("Combination outside the published comparison")
    torch.manual_seed(seed)
    location = model_path or MODEL
    kwargs = {"local_files_only": True} if model_path else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(location, **kwargs)
    pretrained = AutoModelForMaskedLM.from_pretrained(
        location, torch_dtype=torch.float32, attn_implementation="eager", **kwargs)
    model = BindingSubstitutionFlow(pretrained, tokenizer.convert_tokens_to_ids(list(AA)),
                                    tokenizer(WT, return_tensors="pt")["input_ids"][0])
    if backbone == "random":
        from .randomization import replace_pretrained_weights
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(10000 + seed)
            random = AutoModelForMaskedLM.from_config(model.config, attn_implementation="eager")
        replace_pretrained_weights(model, random)
    if objective in ("pair", "potential"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20000 + seed)
            model = (EndpointPair if objective == "pair" else EndpointPotential)(model)
    return model.to(device), tokenizer


def train(args):
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = build_model(args.objective, args.seed, args.backbone, args.device, args.model_path)
    with np.load(args.edges, allow_pickle=False) as z:
        x, y, labels = z["source_tokens"], z["target_tokens"], z["qualifies"]
    if len(x) != 104000 or x.shape != y.shape or x.shape[1] != 58:
        raise ValueError("Expected the released 104,000-edge training allocation")
    changed = x != y
    if not (changed.sum(1) == 1).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid one-edit edges or labels")
    pos = changed.argmax(1)
    vocabulary = {int(v): i for i, v in enumerate(model.aa_ids.cpu())}
    events = pos * 20 + np.array([vocabulary[int(v)] for v in y[np.arange(len(y)), pos]])
    arrays = {k: torch.as_tensor(v, device=args.device) for k, v in dict(
        source_tokens=x, target_tokens=y, qualifies=labels, events=events).items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=1e-4, weight_decay=.01)
    model.train()
    for epoch in range(3):
        order, times = epoch_schedule(len(x), args.seed, epoch)
        for start in range(0, len(x), 64):
            ix = torch.as_tensor(order[start:start + 64], device=args.device)
            stats = optimizer_step(args.objective, model, optimizer,
                                   {k: v[ix] for k, v in arrays.items()},
                                   torch.as_tensor(times[start:start + 64], device=args.device),
                                   microbatch=args.microbatch)
        print(f"epoch={epoch + 1} loss={stats['loss']:.6g}", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(params=model.trainable_state(), objective=args.objective, seed=args.seed,
                    backbone=args.backbone, revision=REVISION, updates=4875), args.output)


def score(args):
    from .scoring import score_paths
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, tokenizer = build_model(checkpoint["objective"], checkpoint["seed"],
                                    checkpoint["backbone"], args.device, args.model_path)
    model.load_trainable_state(checkpoint["params"])
    model.eval()
    # Read only identities and sequences. No measured outcome is a scoring input.
    columns = ["assay", "source_id", "candidate_id", "source_sequence", "target_sequence"]
    jobs = pd.read_csv(args.jobs, usecols=columns)
    if jobs.duplicated(["assay", "source_id", "candidate_id"]).any():
        raise ValueError("Duplicate scoring jobs")
    pieces = []
    for start in range(0, len(jobs), 32):
        part = jobs.iloc[start:start + 32].reset_index(drop=True)
        if checkpoint["objective"] in ("pair", "potential"):
            x = tokenizer(part.source_sequence.tolist(), return_tensors="pt")["input_ids"].to(args.device)
            y = tokenizer(part.target_sequence.tolist(), return_tensors="pt")["input_ids"].to(args.device)
            with torch.no_grad():
                values = model(x, y, torch.full((len(x),), .5, device=args.device)).cpu().numpy()
            result = part[["assay", "source_id", "candidate_id"]].copy()
            result["score"] = values
            result["intervention"], result["order_id"] = "endpoint", "ascending"
        else:
            result = score_paths(model, part, mode=args.mode, order_id=args.order, tokenizer=tokenizer)
        pieces.append(result)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(pieces, ignore_index=True).to_csv(args.output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("edges")
    fit.add_argument("output")
    fit.add_argument("--objective", choices=["flow", "ar", "pair", "potential"], default="flow")
    fit.add_argument("--backbone", choices=["pretrained", "random"], default="pretrained")
    fit.add_argument("--seed", type=int, choices=[43, 71, 101], default=43)
    fit.add_argument("--microbatch", type=int, choices=[1, 2, 4, 8, 16, 32, 64], default=64)
    inference = sub.add_parser("score")
    inference.add_argument("checkpoint")
    inference.add_argument("jobs")
    inference.add_argument("output")
    inference.add_argument("--mode", choices=["dynamic", "frozen_parent", "fixed_support", "reference_context"], default="dynamic")
    inference.add_argument("--order", choices=["ascending", "descending", "perm1729", "perm1730", "perm1731", "perm1732"], default="ascending")
    for p in (fit, inference):
        p.add_argument("--device", default="cpu")
        p.add_argument("--model-path", help="Optional local copy of the pinned ESM snapshot")
    args = parser.parse_args()
    (train if args.command == "train" else score)(args)


if __name__ == "__main__":
    main()
