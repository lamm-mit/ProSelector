import torch

from proselector.evolution.contextual import ContextualEvolutionaryScorer
from proselector.evolution.models import EvolutionaryScorer


def test_zero_residual_matches_base_model():
    base = EvolutionaryScorer()
    contextual = ContextualEvolutionaryScorer(base, context_dim=8)
    features = torch.randn(4, base.input_dim)
    context = torch.randn(4, 8)
    base_prediction = base.predict("substitution", features)
    contextual_prediction = contextual.predict("substitution", features, context)
    assert torch.allclose(
        base_prediction["identity_logits"], contextual_prediction["identity_logits"]
    )
    assert torch.allclose(
        base_prediction["event_logits"], contextual_prediction["event_logits"]
    )


def test_contextual_checkpoint_round_trip(tmp_path):
    model = ContextualEvolutionaryScorer(EvolutionaryScorer(), context_dim=8)
    path = tmp_path / "contextual.pt"
    model.save(path, {"backbone": "frozen-test"})
    restored = ContextualEvolutionaryScorer.load(path)
    features = torch.randn(2, model.base.input_dim)
    context = torch.randn(2, 8)
    assert torch.allclose(
        model.predict("insertion", features, context)["event_logits"],
        restored.predict("insertion", features, context)["event_logits"],
    )
