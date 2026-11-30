"""The inference exports must load on CPU with the published architectures."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from proselector.evolution import ContextualEvolutionaryScorer, EvolutionaryScorer
from proselector.trpb.model import Editor

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("arm", ["flow", "ar"])
@pytest.mark.parametrize("seed", [43, 71, 101])
def test_trpb_export(arm, seed):
    model_name = f"{arm}_{seed}"
    weights = ROOT / "weights/trpb"
    recorded = json.loads((weights / "provenance.json").read_text())[model_name]
    path = weights / f"{model_name}.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == recorded["file_sha256"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert (saved["arm"], saved["seed"], recorded["step"]) == (arm, seed, 44460)
    editor = Editor(arm)
    editor.load_state_dict(saved["model"], strict=True)
    assert sum(x.numel() for x in editor.parameters()) == 532437


def test_archived_evolutionary_models_load():
    model = EvolutionaryScorer.load(ROOT / "weights/evolution.pt")
    assert sum(x.numel() for x in model.parameters()) == 30303
    contextual = ContextualEvolutionaryScorer.load(ROOT / "weights/evolution_contextual.pt")
    assert contextual.context_dim == 1280
