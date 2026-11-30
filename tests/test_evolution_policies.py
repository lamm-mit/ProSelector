import numpy as np

from proselector.evolution.policies import (
    parallel_top_b_policy,
    reverse_time,
    sequential_policy,
    time_free,
)
from proselector.evolution.sampling import EditCandidate


class RecordingProvider:
    def __init__(self):
        self.calls = []

    def __call__(self, sequence, time, used):
        self.calls.append((sequence, time, used))
        candidates = []
        for position, residue in enumerate(sequence):
            if residue == "-" or ("substitution", position) in used:
                continue
            identity = np.zeros(20)
            identity[(position + 1) % 20] = 1.0
            candidates.append(EditCandidate("substitution", position, 0.8, identity))
        return candidates


def test_fixed_step_recomputes_state_and_time():
    provider = RecordingProvider()
    result = sequential_policy("AC", provider, np.random.default_rng(4), budget=2)
    assert len(result.edits) == 2
    assert provider.calls[0][0] == "AC"
    assert any(call[0] != "AC" for call in provider.calls[1:])
    assert {call[1] for call in provider.calls[:2]} == {0.0, 0.5}


def test_time_wrappers_transform_only_time():
    provider = RecordingProvider()
    time_free(provider)("AC", 0.1, frozenset())
    reverse_time(provider)("AC", 0.2, frozenset())
    assert provider.calls[0][1] == 0.5
    assert provider.calls[1][1] == 0.8


def test_parallel_top_b_is_fixed_source_control():
    provider = RecordingProvider()
    result = parallel_top_b_policy("ACD", provider, budget=2)
    assert len(result.edits) == 2
    assert provider.calls[0][0] == "ACD"
    assert result.policy == "parallel_top_b"
