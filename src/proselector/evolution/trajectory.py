from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np
import torch

from .calibration import probability_to_hazard
from .constants import AMINO_ACIDS, AA_TO_INDEX
from .features import build_features
from .models import EvolutionaryScorer
from .sampling import EditCandidate, EditEvent, apply_aligned_event


class CandidateProvider(Protocol):
    def __call__(
        self, sequence: str, time: float, used: frozenset[tuple[str, int]]
    ) -> Sequence[EditCandidate]: ...


@dataclass(frozen=True)
class RequestedEdit:
    operation: str
    position: int
    residue: str | None = None
    waiting_time: float = 0.0


@dataclass(frozen=True)
class TrajectoryStep:
    step: int
    sequence_before: str
    sequence_after: str
    start_time: float
    event_time: float
    waiting_time: float
    operation: str
    position: int
    residue: str | None
    total_rate: float
    event_rate: float
    identity_probability: float
    survival_nll: float
    event_rate_nll: float
    identity_nll: float
    path_nll: float
    conditional_edit_nll: float


@dataclass(frozen=True)
class TrajectoryResult:
    initial_sequence: str
    final_sequence: str
    start_time: float
    final_time: float
    horizon: float | None
    steps: tuple[TrajectoryStep, ...]
    event_path_nll: float
    terminal_survival_nll: float
    total_path_nll: float
    conditional_edit_nll: float

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "steps": [asdict(step) for step in self.steps],
        }


def _candidate_rates(candidates: Sequence[EditCandidate]) -> np.ndarray:
    if not candidates:
        return np.empty(0, dtype=float)
    rates = probability_to_hazard(
        np.asarray([candidate.event_probability for candidate in candidates], dtype=float)
    )
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("Candidate rates must be finite and non-negative")
    return rates


def _identity_probability(candidate: EditCandidate, residue: str | None) -> float:
    if candidate.operation == "deletion":
        if residue is not None:
            raise ValueError("Deletion cannot have a destination residue")
        return 1.0
    if residue not in AA_TO_INDEX or candidate.identity_probability is None:
        raise ValueError(f"{candidate.operation} requires a valid destination residue")
    probabilities = np.asarray(candidate.identity_probability, dtype=float)
    if probabilities.shape != (20,) or probabilities.sum() <= 0:
        raise ValueError("Identity probabilities must have shape [20] and positive mass")
    probabilities = probabilities / probabilities.sum()
    return float(probabilities[AA_TO_INDEX[residue]])


def _find_candidate(
    candidates: Sequence[EditCandidate], operation: str, position: int
) -> tuple[int, EditCandidate]:
    matches = [
        (index, candidate)
        for index, candidate in enumerate(candidates)
        if candidate.operation == operation and candidate.position == position
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one candidate for {(operation, position)}, found {len(matches)}"
        )
    return matches[0]


def score_requested_path(
    initial_sequence: str,
    edits: Sequence[RequestedEdit],
    provider: CandidateProvider,
    *,
    start_time: float = 0.0,
    horizon: float | None = None,
    transition: Callable[[str, EditEvent], str] = apply_aligned_event,
    mask_used_actions: bool = True,
) -> TrajectoryResult:
    """Score a path under a piecewise-constant CTMC approximation.

    Rates are recomputed from the current state and current time after every edit.
    Between events they are held constant, so the survival contribution over a
    waiting interval is exactly ``total_rate * waiting_time``.
    """
    if not 0 <= start_time <= 1:
        raise ValueError("start_time must lie in [0, 1]")
    state = initial_sequence
    time = float(start_time)
    used: set[tuple[str, int]] = set()
    steps: list[TrajectoryStep] = []
    event_path_nll = 0.0
    conditional_nll = 0.0

    for step_index, requested in enumerate(edits, 1):
        if requested.waiting_time < 0:
            raise ValueError("waiting times must be non-negative")
        candidates = list(provider(state, time, frozenset(used)))
        rates = _candidate_rates(candidates)
        total_rate = float(rates.sum())
        if total_rate <= 0:
            raise ValueError("Path has no positive-rate candidate")
        candidate_index, candidate = _find_candidate(
            candidates, requested.operation, requested.position
        )
        event_rate = float(rates[candidate_index])
        if event_rate <= 0:
            raise ValueError("Requested event has zero rate")
        identity_probability = _identity_probability(candidate, requested.residue)
        if identity_probability <= 0:
            raise ValueError("Requested event has zero identity probability")

        event_time = time + float(requested.waiting_time)
        if horizon is not None and event_time > horizon + 1e-12:
            raise ValueError("Requested event occurs after the scoring horizon")
        if event_time > 1 + 1e-12:
            raise ValueError("Normalized event time exceeds 1")

        survival_nll = total_rate * float(requested.waiting_time)
        event_rate_nll = -math.log(event_rate)
        identity_nll = -math.log(identity_probability)
        step_path_nll = survival_nll + event_rate_nll + identity_nll
        step_conditional_nll = -math.log(event_rate / total_rate) + identity_nll
        event = EditEvent(
            requested.operation,
            requested.position,
            requested.residue,
            requested.waiting_time,
        )
        next_state = transition(state, event)
        steps.append(
            TrajectoryStep(
                step=step_index,
                sequence_before=state,
                sequence_after=next_state,
                start_time=time,
                event_time=event_time,
                waiting_time=float(requested.waiting_time),
                operation=requested.operation,
                position=requested.position,
                residue=requested.residue,
                total_rate=total_rate,
                event_rate=event_rate,
                identity_probability=identity_probability,
                survival_nll=survival_nll,
                event_rate_nll=event_rate_nll,
                identity_nll=identity_nll,
                path_nll=step_path_nll,
                conditional_edit_nll=step_conditional_nll,
            )
        )
        event_path_nll += step_path_nll
        conditional_nll += step_conditional_nll
        state = next_state
        time = event_time
        if mask_used_actions:
            used.add((requested.operation, requested.position))

    terminal_survival_nll = 0.0
    if horizon is not None:
        if horizon < time:
            raise ValueError("horizon precedes the final event")
        candidates = list(provider(state, time, frozenset(used)))
        terminal_survival_nll = float(_candidate_rates(candidates).sum()) * (horizon - time)

    return TrajectoryResult(
        initial_sequence=initial_sequence,
        final_sequence=state,
        start_time=float(start_time),
        final_time=time,
        horizon=horizon,
        steps=tuple(steps),
        event_path_nll=event_path_nll,
        terminal_survival_nll=terminal_survival_nll,
        total_path_nll=event_path_nll + terminal_survival_nll,
        conditional_edit_nll=conditional_nll,
    )


def sample_trajectory(
    initial_sequence: str,
    provider: CandidateProvider,
    rng: np.random.Generator,
    *,
    start_time: float = 0.0,
    horizon: float = 1.0,
    max_events: int = 20,
    transition: Callable[[str, EditEvent], str] = apply_aligned_event,
    mask_used_actions: bool = True,
) -> TrajectoryResult:
    if max_events < 0 or not start_time <= horizon <= 1:
        raise ValueError("Invalid trajectory horizon or event budget")
    state = initial_sequence
    time = float(start_time)
    used: set[tuple[str, int]] = set()
    requested: list[RequestedEdit] = []

    for _ in range(max_events):
        candidates = list(provider(state, time, frozenset(used)))
        rates = _candidate_rates(candidates)
        total_rate = float(rates.sum())
        if total_rate <= 0:
            break
        waiting_time = float(rng.exponential(1.0 / total_rate))
        if time + waiting_time > horizon:
            break
        index = int(rng.choice(len(candidates), p=rates / total_rate))
        candidate = candidates[index]
        residue = None
        if candidate.operation != "deletion":
            identity = np.asarray(candidate.identity_probability, dtype=float)
            if identity.shape != (20,) or identity.sum() <= 0:
                raise ValueError("Identity probabilities must have positive 20-way mass")
            identity = identity / identity.sum()
            residue = AMINO_ACIDS[int(rng.choice(20, p=identity))]
        event = EditEvent(candidate.operation, candidate.position, residue, waiting_time)
        state = transition(state, event)
        requested.append(
            RequestedEdit(candidate.operation, candidate.position, residue, waiting_time)
        )
        time += waiting_time
        if mask_used_actions:
            used.add((candidate.operation, candidate.position))

    return score_requested_path(
        initial_sequence,
        requested,
        provider,
        start_time=start_time,
        horizon=horizon,
        transition=transition,
        mask_used_actions=mask_used_actions,
    )


def score_edit_set(
    initial_sequence: str,
    edits: Sequence[RequestedEdit],
    provider: CandidateProvider,
    *,
    max_exact_events: int = 7,
    sampled_orders: int = 512,
    seed: int = 0,
    transition: Callable[[str, EditEvent], str] = apply_aligned_event,
    mask_used_actions: bool = True,
) -> dict:
    """Marginalize conditional edit probabilities, assigning invalid orders zero mass."""
    base = [RequestedEdit(edit.operation, edit.position, edit.residue, 0.0) for edit in edits]
    n = len(base)
    if n == 0:
        return {"edit_set_nll": 0.0, "valid_orders": 1, "orders_evaluated": 1, "exact": True}
    exact = n <= max_exact_events
    if exact:
        orders: Iterable[tuple[RequestedEdit, ...]] = itertools.permutations(base)
        expected_orders = math.factorial(n)
    else:
        rng = np.random.default_rng(seed)
        orders = (tuple(base[index] for index in rng.permutation(n)) for _ in range(sampled_orders))
        expected_orders = sampled_orders

    log_probabilities = []
    evaluated = 0
    for order in orders:
        evaluated += 1
        try:
            result = score_requested_path(
                initial_sequence,
                order,
                provider,
                transition=transition,
                mask_used_actions=mask_used_actions,
            )
        except ValueError:
            continue
        log_probabilities.append(-result.conditional_edit_nll)
    if not log_probabilities:
        return {
            "edit_set_nll": math.inf,
            "valid_orders": 0,
            "orders_evaluated": evaluated,
            "exact": exact,
        }
    values = np.asarray(log_probabilities, dtype=float)
    maximum = float(values.max())
    log_sum = maximum + math.log(float(np.exp(values - maximum).sum()))
    if not exact:
        log_sum += math.lgamma(n + 1) - math.log(evaluated)
    return {
        "edit_set_nll": float(-log_sum),
        "valid_orders": len(values),
        "orders_evaluated": expected_orders,
        "exact": exact,
    }


class AlignedProfileProvider:
    """Build model candidates from the current aligned state at every step."""

    def __init__(self, model: EvolutionaryScorer, profiles: np.ndarray):
        profiles = np.asarray(profiles, dtype=np.float32)
        if profiles.ndim != 2 or profiles.shape[1] != 20:
            raise ValueError("profiles must have shape [alignment_width, 20]")
        self.model = model
        self.profiles = profiles

    def __call__(
        self, sequence: str, time: float, used: frozenset[tuple[str, int]]
    ) -> Sequence[EditCandidate]:
        if len(sequence) != len(self.profiles):
            raise ValueError("Aligned sequence and profile widths differ")
        candidates: list[EditCandidate] = []
        self.model.eval()
        with torch.no_grad():
            for operation in ("substitution", "deletion", "insertion"):
                positions = []
                sources = []
                for position, residue in enumerate(sequence):
                    valid = residue in AA_TO_INDEX if operation != "insertion" else residue == "-"
                    if not valid or (operation, position) in used:
                        continue
                    positions.append(position)
                    if residue in AA_TO_INDEX:
                        sources.append(AA_TO_INDEX[residue])
                    else:
                        sources.append(int(self.profiles[position].argmax()))
                if not positions:
                    continue
                features = build_features(
                    np.asarray(sources), self.profiles[positions], float(time)
                )
                predictions = self.model.predict(operation, features)
                event = predictions["event_probability"].cpu().numpy()
                identity = predictions["identity_probability"].cpu().numpy()
                for local, position in enumerate(positions):
                    probabilities = identity[local].copy()
                    if operation == "substitution":
                        probabilities[AA_TO_INDEX[sequence[position]]] = 0.0
                        if probabilities.sum() <= 0:
                            probabilities[:] = 1.0
                            probabilities[AA_TO_INDEX[sequence[position]]] = 0.0
                        probabilities /= probabilities.sum()
                    candidates.append(
                        EditCandidate(
                            operation=operation,
                            position=position,
                            event_probability=float(event[local]),
                            identity_probability=None if operation == "deletion" else probabilities,
                        )
                    )
        return candidates
