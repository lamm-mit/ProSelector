"""Real ESM-layer forward/backward tests on a small randomly initialized model."""
import pytest
import torch
from proselector.gb1.config import AA, WT
from proselector.gb1.model import BindingSubstitutionFlow
from proselector.gb1.endpoint_models import EndpointPair, EndpointPotential
from proselector.gb1.training import loss_for
from proselector.gb1.adaptation import forward_extended


@pytest.fixture
def model_and_batch():
    transformers = pytest.importorskip("transformers")
    config = transformers.EsmConfig(vocab_size=25, hidden_size=24, num_hidden_layers=1,
                                    num_attention_heads=4, intermediate_size=48,
                                    pad_token_id=0, mask_token_id=24, token_dropout=False,
                                    hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
    base = transformers.EsmForMaskedLM(config)
    ids = list(range(3, 23))
    reference = torch.tensor([1] + [ids[AA.index(a)] for a in WT] + [2])
    model = BindingSubstitutionFlow(base, ids, reference, bottleneck=8)
    x = reference[None].clone()
    x[0, 2] = ids[0]
    y = x.clone()
    y[0, 3] = ids[1]
    return model, dict(source_tokens=x, target_tokens=y, qualifies=torch.ones(1),
                       events=torch.tensor([3 * 20 + 1]))


@pytest.mark.parametrize("objective", ["flow", "ar", "pair", "potential"])
def test_losses_preserve_frozen_backbone_gradients(objective, model_and_batch):
    model, batch = model_and_batch
    if objective in ("pair", "potential"):
        model = (EndpointPair if objective == "pair" else EndpointPotential)(model)
    loss = loss_for(objective, model, batch, torch.tensor([.5]))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for _, p in model.original_named_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
    assert all(b.condition is None for b in model.blocks)


def test_extended_forward_matches_one_step_training(model_and_batch):
    model, batch = model_and_batch
    model.eval()
    x = batch["source_tokens"]
    regular = model(x, t=.5, requested_delta_z=1., condition_present=True)
    available = regular["legal_mask"].any(-1)
    extended = forward_extended(model, x, available, t=.5, condition=1.)
    torch.testing.assert_close(regular["log_h"], extended)
