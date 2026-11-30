import math

import numpy as np
import pytest
import torch

from proselector.evolution.sampling import EditCandidate
from proselector.evolution.trajectory import (
    AlignedProfileProvider,
    RequestedEdit,
    sample_trajectory,
    score_edit_set,
    score_requested_path,
)


def event_probability(rate):
    return 1.0 - math.exp(-rate)


def fixed_provider(sequence, time, used):
    del sequence, time
    identity = np.zeros(20)
    identity[1] = 0.25
    identity[2] = 0.75
    candidates = [
        EditCandidate("substitution", 0, event_probability(0.3), identity),
        EditCandidate("deletion", 1, event_probability(0.2)),
    ]
    return [
        candidate
        for candidate in candidates
        if (candidate.operation, candidate.position) not in used
    ]


def test_ctmc_path_matches_analytic_likelihood():
    result = score_requested_path(
        "AC",
        [RequestedEdit("substitution", 0, "C", 0.4)],
        fixed_provider,
        horizon=1.0,
    )
    expected_event = 0.5 * 0.4 - math.log(0.3) - math.log(0.25)
    expected_terminal = 0.2 * 0.6
    assert result.event_path_nll == pytest.approx(expected_event)
    assert result.terminal_survival_nll == pytest.approx(expected_terminal)
    assert result.total_path_nll == pytest.approx(expected_event + expected_terminal)


def test_provider_sees_updated_state_and_time():
    calls = []

    def provider(sequence, time, used):
        calls.append((sequence, time, used))
        identity = np.zeros(20)
        identity[1] = 1.0
        candidates = [
            EditCandidate("substitution", 0, 0.4, identity),
            EditCandidate("deletion", 1, 0.2),
        ]
        return [
            candidate
            for candidate in candidates
            if (candidate.operation, candidate.position) not in used
        ]

    result = score_requested_path(
        "AC",
        [
            RequestedEdit("substitution", 0, "C", 0.1),
            RequestedEdit("deletion", 1, None, 0.2),
        ],
        provider,
    )
    assert result.final_sequence == "C-"
    assert calls[0][0] == "AC"
    assert calls[1][0] == "CC"
    assert calls[1][1] == pytest.approx(0.1)
    assert ("substitution", 0) in calls[1][2]


def test_sampled_trajectory_is_rescored_and_valid():
    result = sample_trajectory(
        "AC",
        fixed_provider,
        np.random.default_rng(3),
        horizon=1.0,
        max_events=2,
    )
    assert result.final_time <= 1.0
    assert len(result.steps) <= 2
    assert math.isfinite(result.total_path_nll)


def test_edit_set_marginalizes_both_valid_orders():
    identity = np.zeros(20)
    identity[1] = 1.0

    def provider(sequence, time, used):
        del sequence, time
        candidates = [
            EditCandidate("substitution", 0, 0.3, identity),
            EditCandidate("deletion", 1, 0.3),
        ]
        return [
            candidate
            for candidate in candidates
            if (candidate.operation, candidate.position) not in used
        ]

    result = score_edit_set(
        "AC",
        [RequestedEdit("substitution", 0, "C"), RequestedEdit("deletion", 1)],
        provider,
    )
    assert result["exact"] is True
    assert result["valid_orders"] == 2
    assert result["edit_set_nll"] == pytest.approx(0.0)


def test_sampled_edit_set_matches_exact_mass_with_invalid_orders():
    identity = np.zeros(20)
    identity[1] = 1.0

    def provider(sequence, time, used):
        del time
        candidates = [EditCandidate("deletion", 1, 0.3)]
        if sequence[1] != "-":
            candidates.append(EditCandidate("substitution", 0, 0.3, identity))
        return [
            candidate
            for candidate in candidates
            if (candidate.operation, candidate.position) not in used
        ]

    edits = [RequestedEdit("substitution", 0, "C"), RequestedEdit("deletion", 1)]
    exact = score_edit_set("AC", edits, provider)
    sampled = score_edit_set(
        "AC", edits, provider, max_exact_events=0, sampled_orders=8, seed=1,
    )
    assert exact["exact"] is True
    assert exact["valid_orders"] == 1
    assert exact["orders_evaluated"] == 2
    assert exact["edit_set_nll"] == pytest.approx(math.log(2))
    assert sampled["exact"] is False
    assert sampled["valid_orders"] == 4
    assert sampled["orders_evaluated"] == 8
    assert sampled["edit_set_nll"] == pytest.approx(math.log(2))


def test_sampled_edit_set_preserves_all_valid_mass():
    edits = [RequestedEdit("substitution", 0, "C"), RequestedEdit("deletion", 1)]
    result = score_edit_set(
        "AC", edits, fixed_provider, max_exact_events=0, sampled_orders=8, seed=1,
    )
    assert result["exact"] is False
    assert result["valid_orders"] == result["orders_evaluated"] == 8
    assert result["edit_set_nll"] == pytest.approx(math.log(4))


@pytest.mark.parametrize("max_exact_events", [0, 7])
def test_empty_edit_set_has_unit_mass(max_exact_events):
    result = score_edit_set(
        "AC", [], fixed_provider, max_exact_events=max_exact_events,
        sampled_orders=0,
    )
    assert result == {
        "edit_set_nll": 0.0, "valid_orders": 1, "orders_evaluated": 1, "exact": True,
    }


@pytest.mark.parametrize("max_exact_events, expected_orders", [(0, 8), (7, 2)])
def test_all_invalid_edit_orders_have_zero_mass(max_exact_events, expected_orders):
    result = score_edit_set(
        "AC", [RequestedEdit("insertion", 0, "C"), RequestedEdit("deletion", 1)],
        fixed_provider, max_exact_events=max_exact_events, sampled_orders=8,
    )
    assert result == {
        "edit_set_nll": math.inf,
        "valid_orders": 0,
        "orders_evaluated": expected_orders,
        "exact": max_exact_events == 7,
    }


def test_no_sampled_orders_have_zero_mass():
    result = score_edit_set(
        "AC", [RequestedEdit("deletion", 1)], fixed_provider,
        max_exact_events=0, sampled_orders=0,
    )
    assert result == {
        "edit_set_nll": math.inf, "valid_orders": 0,
        "orders_evaluated": 0, "exact": False,
    }


def test_edit_set_can_keep_previously_edited_actions_in_state_space():
    seen = []
    identity = np.zeros(20)
    identity[1] = 1.0

    def provider(sequence, time, used):
        del sequence, time
        seen.append(used)
        return [EditCandidate("substitution", 0, 0.5, identity)]

    score_edit_set(
        "A", [RequestedEdit("substitution", 0, "C")], provider,
        mask_used_actions=False,
    )
    assert seen == [frozenset()]


def test_aligned_provider_rebuilds_current_residue_and_time_features():
    class RecordingModel:
        def __init__(self):
            self.features = []

        def eval(self):
            return self

        def predict(self, operation, features):
            self.features.append((operation, features.clone()))
            count = len(features)
            return {
                "event_probability": torch.full((count,), 0.2),
                "identity_probability": torch.full((count, 20), 0.05),
            }

    model = RecordingModel()
    provider = AlignedProfileProvider(model, np.ones((2, 20)))
    provider("A-", 0.1, frozenset())
    first = model.features[0][1]
    provider("C-", 0.7, frozenset())
    second = model.features[3][1]
    assert first[0, 0] == 1
    assert second[0, 1] == 1
    assert first[0, -1] == pytest.approx(0.1)
    assert second[0, -1] == pytest.approx(0.7)
