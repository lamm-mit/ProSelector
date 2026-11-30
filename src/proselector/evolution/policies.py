from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .calibration import probability_to_hazard
from .constants import AMINO_ACIDS
from .sampling import EditCandidate, EditEvent, apply_aligned_event
from .trajectory import CandidateProvider, RequestedEdit, TrajectoryResult, score_requested_path


@dataclass(frozen=True)
class PolicyResult:
    policy: str
    initial_sequence: str
    final_sequence: str
    edits: tuple[RequestedEdit, ...]
    score: TrajectoryResult


def _draw_residue(candidate: EditCandidate, rng: np.random.Generator) -> str | None:
    if candidate.operation == "deletion":
        return None
    probabilities = np.asarray(candidate.identity_probability, dtype=float)
    if probabilities.shape != (20,) or probabilities.sum() <= 0:
        raise ValueError("Identity probabilities must have positive 20-way mass")
    probabilities /= probabilities.sum()
    return AMINO_ACIDS[int(rng.choice(20, p=probabilities))]


def _select(
    candidates: Sequence[EditCandidate], rng: np.random.Generator, deterministic: bool
) -> EditCandidate:
    if not candidates:
        raise ValueError("No valid edit candidates")
    rates = probability_to_hazard(
        np.asarray([candidate.event_probability for candidate in candidates], dtype=float)
    )
    if deterministic:
        return candidates[int(rates.argmax())]
    return candidates[int(rng.choice(len(candidates), p=rates / rates.sum()))]


def sequential_policy(
    initial_sequence: str,
    provider: CandidateProvider,
    rng: np.random.Generator,
    *,
    budget: int,
    policy: str = "fixed_step",
    deterministic: bool = False,
    transition: Callable[[str, EditEvent], str] = apply_aligned_event,
    mask_used_actions: bool = True,
) -> PolicyResult:
    """Generate exactly ``budget`` sequential edits with state recomputation."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    state = initial_sequence
    used: set[tuple[str, int]] = set()
    edits: list[RequestedEdit] = []
    for step in range(budget):
        time = step / max(budget, 1)
        candidates = list(
            provider(state, time, frozenset(used) if mask_used_actions else frozenset())
        )
        if not candidates:
            break
        candidate = _select(candidates, rng, deterministic)
        residue = _draw_residue(candidate, rng)
        waiting_time = 1.0 / (budget + 1) if budget else 0.0
        edit = RequestedEdit(
            candidate.operation, candidate.position, residue, waiting_time
        )
        state = transition(
            state,
            EditEvent(candidate.operation, candidate.position, residue, waiting_time),
        )
        edits.append(edit)
        if mask_used_actions:
            used.add((candidate.operation, candidate.position))
    score = score_requested_path(
        initial_sequence, edits, provider, horizon=1.0, transition=transition,
        mask_used_actions=mask_used_actions,
    )
    return PolicyResult(policy, initial_sequence, state, tuple(edits), score)


def parallel_top_b_policy(
    initial_sequence: str,
    provider: CandidateProvider,
    *,
    budget: int,
    time: float = 0.5,
    transition: Callable[[str, EditEvent], str] = apply_aligned_event,
    mask_used_actions: bool = False,
) -> PolicyResult:
    """Select top-B actions once, intentionally omitting sequential updates."""
    candidates = list(provider(initial_sequence, time, frozenset()))
    rates = probability_to_hazard(
        np.asarray([candidate.event_probability for candidate in candidates], dtype=float)
    )
    selected = np.argsort(-rates)[:budget]
    state = initial_sequence
    edits: list[RequestedEdit] = []
    for index in selected:
        candidate = candidates[int(index)]
        residue = None
        if candidate.operation != "deletion":
            residue = AMINO_ACIDS[int(np.asarray(candidate.identity_probability).argmax())]
        edit = RequestedEdit(candidate.operation, candidate.position, residue, 0.0)
        try:
            state = transition(
                state, EditEvent(candidate.operation, candidate.position, residue, 0.0)
            )
        except ValueError:
            continue
        edits.append(edit)
    score = score_requested_path(
        initial_sequence, edits, provider, transition=transition,
        mask_used_actions=mask_used_actions,
    )
    return PolicyResult("parallel_top_b", initial_sequence, state, tuple(edits), score)


class TimeTransformProvider:
    def __init__(self, provider: CandidateProvider, transform: Callable[[float], float]):
        self.provider = provider
        self.transform = transform

    def __call__(self, sequence: str, time: float, used: frozenset[tuple[str, int]]):
        return self.provider(sequence, float(self.transform(time)), used)


def time_free(provider: CandidateProvider, fixed_time: float = 0.5) -> TimeTransformProvider:
    return TimeTransformProvider(provider, lambda _: fixed_time)


def reverse_time(provider: CandidateProvider) -> TimeTransformProvider:
    return TimeTransformProvider(provider, lambda time: 1.0 - time)
