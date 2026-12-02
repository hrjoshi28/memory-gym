"""Keep competing rule fits through writes and choose among them at read time."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from memory_gym.experiments.mixed_rule_memory import _predict, _project, exact_hit_read
from memory_gym.experiments.mixed_rule_selection import EVIDENCE_FEATURES, predict_candidates
from memory_gym.tasks.mixed_rule_stream import FAMILY_NAMES, INPUT_DIM, candidate_features

_SOFT_INLIER = EVIDENCE_FEATURES.index("soft_inlier_fraction")


@dataclass
class ParallelState:
    rules: torch.Tensor
    inverse_covariance: torch.Tensor
    score: torch.Tensor

    def bytes_per_history(self) -> int:
        """Count the physical tensor payload of all retained hypotheses."""
        tensors = (self.rules, self.inverse_covariance, self.score)
        return sum(tensor.untyped_storage().nbytes() for tensor in tensors) // len(self.rules)


@dataclass
class PackedParallelState:
    rules: torch.Tensor
    covariance_triangle: torch.Tensor
    score: torch.Tensor
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None

    def bytes_per_history(self) -> int:
        tensors = (self.rules, self.covariance_triangle, self.score, self.keys, self.values)
        return sum(t.untyped_storage().nbytes() for t in tensors if t is not None) // len(self.rules)


def _initialize(x, y, prefix, prefix_weights, prefix_evidence, ridge, threshold) -> ParallelState:
    if x.ndim != 3 or x.shape[-1] != INPUT_DIM or y.shape != (*x.shape[:2], 1):
        raise ValueError(f"Expected x[B,T,{INPUT_DIM}] and y[B,T,1].")
    if x.shape[0] == 0 or not 1 <= prefix <= x.shape[1]:
        raise ValueError("Expected a nonempty batch and prefix within the write sequence.")
    candidates = len(FAMILY_NAMES)
    if prefix_weights.shape != (x.shape[0], candidates, INPUT_DIM):
        raise ValueError("Expected one coefficient vector per candidate and history.")
    if prefix_evidence.shape != (x.shape[0], candidates, len(EVIDENCE_FEATURES)):
        raise ValueError("Expected one evidence vector per candidate and history.")
    if not math.isfinite(ridge) or not math.isfinite(threshold) or ridge <= 0 or threshold <= 0:
        raise ValueError("Use a positive finite ridge and threshold.")

    design = candidate_features(x[:, :prefix]).transpose(1, 2)
    rules = prefix_weights.clone(memory_format=torch.contiguous_format)
    residual = (y[:, None, :prefix] - design @ rules.unsqueeze(-1)).abs()
    weight = (threshold / residual.clamp_min(1e-7)).clamp(max=1.0)
    eye = torch.eye(INPUT_DIM, dtype=x.dtype, device=x.device)
    precision = design.mT @ (weight * design) + prefix * ridge * eye
    inverse_covariance = torch.linalg.solve(precision, eye.expand_as(precision))
    score = prefix * prefix_evidence[:, :, _SOFT_INLIER]
    return ParallelState(rules, inverse_covariance, score)


def _update(
    rules: torch.Tensor,
    inverse_covariance: torch.Tensor,
    score: torch.Tensor,
    feature: torch.Tensor,
    value: torch.Tensor,
    threshold: float,
) -> ParallelState:
    error = value - (feature * rules).sum(dim=-1)
    error_abs = error.abs()
    score = score + torch.sigmoid(4 * (1 - error_abs / threshold))
    robust_weight = (threshold / error_abs.clamp_min(1e-7)).clamp(max=1.0)
    direction = (inverse_covariance @ feature.unsqueeze(-1)).squeeze(-1)
    gain = robust_weight / (1 + robust_weight * (feature * direction).sum(dim=-1))
    rules = rules + (gain * error).unsqueeze(-1) * direction
    inverse_covariance = inverse_covariance - gain[:, :, None, None] * (
        direction.unsqueeze(-1) * direction.unsqueeze(-2)
    )
    return ParallelState(rules, inverse_covariance, score)


def write_parallel_with_decisions(
    x: torch.Tensor,
    y: torch.Tensor,
    prefix: int,
    prefix_weights: torch.Tensor,
    prefix_evidence: torch.Tensor,
    *,
    decision_times: tuple[int, ...] = (),
    ridge: float = 0.03,
    threshold: float = 0.35,
) -> tuple[ParallelState, dict[int, torch.Tensor]]:
    """Record one-byte family tags at requested write counts without changing the writer."""
    state = _initialize(x, y, prefix, prefix_weights, prefix_evidence, ridge, threshold)
    checkpoints = set(decision_times)
    if any(not prefix <= t <= x.shape[1] for t in checkpoints):
        raise ValueError("Decision times must lie between the prefix and the last write.")
    tags = {}
    if prefix in checkpoints:
        tags[prefix] = state.score.argmax(dim=-1).to(torch.uint8)
    for t in range(prefix, x.shape[1]):
        state = _update(
            state.rules, state.inverse_covariance, state.score,
            candidate_features(x[:, t]), y[:, t], threshold,
        )
        if t + 1 in checkpoints:
            tags[t + 1] = state.score.argmax(dim=-1).to(torch.uint8)
    return state, tags


def write_parallel(
    x: torch.Tensor,
    y: torch.Tensor,
    prefix: int,
    prefix_weights: torch.Tensor,
    prefix_evidence: torch.Tensor,
    *,
    ridge: float = 0.03,
    threshold: float = 0.35,
) -> ParallelState:
    """Update every expert with robust RLS and keep rolling inlier evidence."""
    state, _ = write_parallel_with_decisions(
        x, y, prefix, prefix_weights, prefix_evidence, ridge=ridge, threshold=threshold,
    )
    return state


def _triangle_indices(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = [(i, j) for i in range(INPUT_DIM) for j in range(i, INPUT_DIM)]
    flat = [i * INPUT_DIM + j for i, j in pairs]
    symmetric = [
        pairs.index((min(i, j), max(i, j))) for i in range(INPUT_DIM) for j in range(INPUT_DIM)
    ]
    # Both lookup tables are fixed by the architecture and contain no history data.
    return torch.tensor(flat, device=device), torch.tensor(symmetric, device=device)


def _retain_record(state: PackedParallelState, key: torch.Tensor, value: torch.Tensor) -> None:
    assert state.keys is not None and state.values is not None
    route = state.score.argmax(dim=-1)
    rows = torch.arange(len(route), device=route.device)
    rule = state.rules[rows, route]
    scores = (state.values - _predict(_project(state.keys, route), rule)).abs().squeeze(-1)
    lowest, replace_index = scores.min(dim=-1)
    new_score = (value - _predict(_project(key[:, None], route), rule).squeeze(1)).abs().squeeze(-1)
    slots = torch.arange(state.keys.shape[1], device=key.device)
    replace = ((replace_index[:, None] == slots) & (new_score > lowest)[:, None]).unsqueeze(-1)
    state.keys = torch.where(replace, key[:, None], state.keys)
    state.values = torch.where(replace, value[:, None], state.values)


def write_packed_parallel(
    x: torch.Tensor,
    y: torch.Tensor,
    prefix: int,
    prefix_weights: torch.Tensor,
    prefix_evidence: torch.Tensor,
    *,
    record_slots: int = 0,
    ridge: float = 0.03,
    threshold: float = 0.35,
) -> PackedParallelState:
    """Keep just the upper triangle between updates, plus optional raw records.

    In exact arithmetic the inverse of the weighted Gram matrix is symmetric,
    and the rank-one inverse update preserves this symmetry.
    """
    if not 0 <= record_slots <= prefix:
        raise ValueError("Record slots must be nonnegative and fit within the prefix.")
    initial = _initialize(x, y, prefix, prefix_weights, prefix_evidence, ridge, threshold)
    flat, symmetric = _triangle_indices(x.device)
    state = PackedParallelState(
        initial.rules, initial.inverse_covariance.flatten(-2).index_select(-1, flat), initial.score,
    )
    del initial
    if record_slots:
        route = state.score.argmax(dim=-1)
        rule = state.rules[torch.arange(len(route), device=x.device), route]
        residual = (y[:, :prefix] - _predict(_project(x[:, :prefix], route), rule)).abs()
        indices = residual.squeeze(-1).topk(record_slots, sorted=False).indices
        state.keys = x[:, :prefix].gather(1, indices[:, :, None].expand(-1, -1, INPUT_DIM))
        state.values = y[:, :prefix].gather(1, indices[:, :, None])

    for t in range(prefix, x.shape[1]):
        # Matrix expansion and inverse updates live in scratch for this step.
        updated = _update(
            state.rules,
            state.covariance_triangle.index_select(-1, symmetric).unflatten(-1, (INPUT_DIM, INPUT_DIM)),
            state.score, candidate_features(x[:, t]), y[:, t], threshold,
        )
        state.rules = updated.rules
        state.covariance_triangle = updated.inverse_covariance.flatten(-2).index_select(-1, flat)
        state.score = updated.score
        del updated
        if record_slots:
            _retain_record(state, x[:, t], y[:, t])
    return state


def read_parallel(
    state: ParallelState | PackedParallelState,
    query: torch.Tensor,
    family: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the chosen family or the current maximum evidence score."""
    if family is None:
        family = state.score.argmax(dim=-1)
    else:
        family = family.long()
    rows = torch.arange(len(family), device=family.device)
    rules = state.rules[rows, family]
    return _predict(_project(query, family), rules), family, rules


def read_parallel_mixture(
    state: ParallelState | PackedParallelState, query: torch.Tensor,
) -> torch.Tensor:
    """Mix rule predictions and return stored raw values on exact hits when available."""
    weighted = state.score.softmax(dim=-1).unsqueeze(-1) * state.rules
    pred = predict_candidates(query, weighted).sum(dim=-1, keepdim=True)
    if isinstance(state, PackedParallelState) and state.keys is not None and state.values is not None:
        return exact_hit_read(state.keys, state.values, query, pred)
    return pred
