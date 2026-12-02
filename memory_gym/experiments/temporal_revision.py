"""Run matched order and prior-exposure controls with streaming MemoryOperators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from memory_gym.core import MemoryOperator
from memory_gym.operators.attention import SoftmaxAttentionMemory
from memory_gym.operators.fast_weights import DeltaRuleMemory
from memory_gym.operators.phase05 import OnlineRidgeRegressionMemory
from memory_gym.tasks.temporal_revision import TemporalRevision, generate_temporal_revision


_SEED_START = 61000
_PHASE_LENGTHS = (16, 64)
_KEY_DIM = 4
_NUM_QUERIES = 48
_RIDGE = 1e-2
_B_ADEQUATE_MSE = 0.10


class _CompactArchive(SoftmaxAttentionMemory):
    """Shift before appending so capped states own only the live records."""

    def update(self, state, key, value):
        if self.max_slots is not None and state["keys"].shape[1] == self.max_slots:
            state = {"keys": state["keys"][:, 1:], "values": state["values"][:, 1:]}
        return super().update(state, key, value)


class _RidgeReadArchive(_CompactArchive):
    """Fit one ridge rule from every record currently retained in the archive."""

    def retrieve(self, state, query):
        return self.retrieve_batch(state, query[:, None])[:, 0]

    def retrieve_batch(self, state, query_keys):
        keys = state["keys"]
        xt = keys.transpose(-1, -2)
        eye = torch.eye(self.key_dim, device=keys.device, dtype=keys.dtype)
        coefficients = torch.linalg.solve(xt @ keys + _RIDGE * eye, xt @ state["values"])
        return query_keys @ coefficients


@dataclass(frozen=True)
class _Metrics:
    order: torch.Tensor
    return_curve: torch.Tensor
    frozen_order_control_max_abs_delta: float
    order_bytes: int
    checkpoint_bytes: tuple[int, ...]


def _operators(phase_writes: int) -> dict[str, MemoryOperator]:
    return {
        "archive_ridge": _RidgeReadArchive(_KEY_DIM, 1),
        "online_ridge": OnlineRidgeRegressionMemory(_KEY_DIM, 1, rls_ridge=_RIDGE),
        "forgetting_ridge": OnlineRidgeRegressionMemory(
            _KEY_DIM, 1, rls_ridge=_RIDGE, forgetting_factor=0.90,
        ),
        "delta": DeltaRuleMemory(_KEY_DIM, 1, eta=0.5),
        "fifo_attention_half_phase": _CompactArchive(
            _KEY_DIM, 1, beta=0.5, max_slots=phase_writes // 2,
        ),
        "fifo_ridge_half_phase": _RidgeReadArchive(_KEY_DIM, 1, max_slots=phase_writes // 2),
        "fifo_ridge_full_phase": _RidgeReadArchive(_KEY_DIM, 1, max_slots=phase_writes),
    }


def _payload_bytes(state: torch.Tensor | dict, batch: int) -> int:
    tensors = (state,) if isinstance(state, torch.Tensor) else state.values()
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(storages.values()) // batch


def _mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (prediction - target).square().mean(dim=(-2, -1))


def _measure(
    operator: MemoryOperator,
    episode: TemporalRevision,
    offsets: tuple[int, ...],
) -> _Metrics:
    a, b, c, returns = episode.first_a, episode.middle_b, episode.first_c, episode.return_a
    query = episode.query_keys
    batch = query.shape[0]
    probes = query.repeat(3, 1, 1)
    all_return_keys = returns.keys.repeat(3, 1, 1)
    all_return_values = returns.values.repeat(3, 1, 1)

    # Paths AB, BA and CB share records by construction. Continue AB and CB
    # with the same fresh A writes, leaving the BA path as a scoring-only lane.
    keys = torch.cat((torch.cat((a.keys, b.keys, c.keys)), torch.cat((b.keys, a.keys, b.keys))), dim=1)
    values = torch.cat((
        torch.cat((a.values, b.values, c.values)), torch.cat((b.values, a.values, b.values)),
    ), dim=1)
    state = operator.init_state(3 * batch, device=query.device, dtype=query.dtype)
    for t in range(keys.shape[1]):
        state = operator.update(state, keys[:, t], values[:, t])

    prediction = operator.retrieve_batch(state, probes).reshape(3, batch, query.shape[1], -1)
    ab, ba, cb = prediction.unbind(0)
    order = torch.stack((
        _mse(ab, episode.query_b), _mse(ba, episode.query_a),
        _mse(ab, episode.query_a), _mse(ba, episode.query_b), _mse(ab, ba),
    ))
    order_bytes = _payload_bytes(state, 3 * batch)
    measure_invariance = isinstance(operator, _RidgeReadArchive) and operator.max_slots is None
    max_delta = float((ab - ba).abs().max()) if measure_invariance else 0.0
    return_losses = [torch.stack((
        _mse(ab, episode.query_a), _mse(cb, episode.query_a),
        _mse(ab, episode.query_b), _mse(cb, episode.query_b),
    ))]
    checkpoint_bytes = [order_bytes]
    start = 0
    for end in offsets[1:]:
        for t in range(start, end):
            state = operator.update(state, all_return_keys[:, t], all_return_values[:, t])
        prediction = operator.retrieve_batch(state, probes).reshape(3, batch, query.shape[1], -1)
        aba, _, cba = prediction.unbind(0)
        return_losses.append(torch.stack((
            _mse(aba, episode.query_a), _mse(cba, episode.query_a),
            _mse(aba, episode.query_b), _mse(cba, episode.query_b),
        )))
        checkpoint_bytes.append(_payload_bytes(state, 3 * batch))
        start = end
    return _Metrics(order, torch.stack(return_losses), max_delta, order_bytes, tuple(checkpoint_bytes))


def _ci(values: np.ndarray, resample: np.ndarray) -> list[float] | None:
    if values.shape[0] < 2:
        return None
    batch_means = values.mean(axis=1)
    return np.quantile(batch_means[resample].mean(axis=1), (0.025, 0.975)).tolist()


def _summarize(
    name: str,
    operator: MemoryOperator,
    runs: list[_Metrics],
    offsets: tuple[int, ...],
    phase_writes: int,
    invariant_floor: float,
    resample: np.ndarray,
) -> dict:
    order = torch.stack([r.order for r in runs]).numpy().astype(np.float64)
    curves = torch.stack([r.return_curve for r in runs]).numpy().astype(np.float64)
    current = 0.5 * (order[:, 0] + order[:, 1])
    stale = 0.5 * (order[:, 2] + order[:, 3])
    order_bytes = runs[0].order_bytes
    raw_record_bytes = (_KEY_DIM + 1) * 4
    raw_ab_bytes = 2 * phase_writes * raw_record_bytes

    rows = []
    for j, offset in enumerate(offsets):
        aba, cba, aba_b, cba_b = (curves[:, j, i] for i in range(4))
        state_bytes = runs[0].checkpoint_bytes[j]
        raw_bytes = (2 * phase_writes + offset) * raw_record_bytes
        rows.append({
            "return_writes": offset,
            "aba_a_mse": float(aba.mean()),
            "cba_a_mse": float(cba.mean()),
            "paired_prior_exposure_gain_mse": float((cba - aba).mean()),
            "paired_prior_exposure_gain_ci95": _ci(cba - aba, resample),
            "aba_b_mse": float(aba_b.mean()),
            "cba_b_mse": float(cba_b.mean()),
            "persistent_bytes": state_bytes,
            "raw_history_bytes": raw_bytes,
            "persistent_to_raw_ratio": state_bytes / raw_bytes,
        })

    # Average the piecewise-linear learning curve on [0, 8] writes.
    end = offsets.index(8)
    gain = curves[:, :end + 1, 1] - curves[:, :end + 1, 0]
    widths = np.diff(offsets[:end + 1])
    early = ((gain[:, 1:] + gain[:, :-1]) * widths[None, :, None]).sum(axis=1) / 16
    adapted_b = (curves[:, 0, 2] <= _B_ADEQUATE_MSE) & (curves[:, 0, 3] <= _B_ADEQUATE_MSE)
    result = {
        "operator": name,
        "window_slots": getattr(operator, "max_slots", None),
        "order_control": {
            "ab_current_b_mse": float(order[:, 0].mean()),
            "ba_current_a_mse": float(order[:, 1].mean()),
            "current_mse": float(current.mean()),
            "stale_mse": float(stale.mean()),
            "paired_stale_minus_current_mse": float((stale - current).mean()),
            "paired_stale_minus_current_ci95": _ci(stale - current, resample),
            "ab_ba_prediction_disagreement_mse": float(order[:, 4].mean()),
            "current_minus_invariant_floor_mse": float(current.mean() - invariant_floor),
            "persistent_bytes": order_bytes,
            "raw_history_bytes": raw_ab_bytes,
            "persistent_to_raw_ratio": order_bytes / raw_ab_bytes,
        },
        "reacquisition": {
            "early_0_to_8_auc_gain_per_write": float(early.mean()),
            "early_0_to_8_auc_gain_per_write_ci95": _ci(early, resample),
            "both_adapted_to_b_histories": int(adapted_b.sum()),
            "early_gain_given_b_adequate": float(early[adapted_b].mean()) if adapted_b.any() else None,
            "checkpoints": rows,
        },
    }
    if name == "archive_ridge":
        max_delta = max(r.frozen_order_control_max_abs_delta for r in runs)
        if max_delta > 1e-4 or current.mean() + 1e-5 < invariant_floor:
            raise AssertionError("Unbounded archive ridge failed the order-invariance control.")
        result["order_control"]["max_ab_ba_absolute_delta"] = max_delta
    return result


@torch.inference_mode()
def run_temporal_revision(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
) -> dict:
    """Evaluate exact same-bag order pairs and matched return-A learning curves."""
    if seed_count < 1 or batch_size < 1:
        raise ValueError("Use at least one seed batch and a positive batch size.")
    resample = np.random.default_rng(61057).integers(0, seed_count, (3000, seed_count))
    worlds = []
    for phase_writes in _PHASE_LENGTHS:
        offsets = (0, 1, 2, 4, 8, 16, 32, 64)
        offsets = tuple(offset for offset in offsets if offset <= phase_writes)
        operators = _operators(phase_writes)
        history_metrics: dict[str, list[_Metrics]] = {name: [] for name in operators}
        floors = []
        for seed in range(_SEED_START, _SEED_START + seed_count):
            episode = generate_temporal_revision(
                seed, batch_size, phase_writes=phase_writes, num_queries=_NUM_QUERIES, key_dim=_KEY_DIM,
            ).to(device)
            floors.append(0.25 * (episode.query_a - episode.query_b).square().mean().cpu())
            for name, operator in operators.items():
                metrics = _measure(operator, episode, offsets)
                history_metrics[name].append(_Metrics(
                    metrics.order.cpu(), metrics.return_curve.cpu(),
                    metrics.frozen_order_control_max_abs_delta, metrics.order_bytes, metrics.checkpoint_bytes,
                ))
        floor = float(torch.stack(floors).mean())
        worlds.append({
            "phase_writes": phase_writes,
            "two_phase_writes": 2 * phase_writes,
            "three_phase_writes": 3 * phase_writes,
            "empirical_order_invariant_mse_floor": floor,
            "operators": [
                _summarize(name, operator, history_metrics[name], offsets, phase_writes, floor, resample)
                for name, operator in operators.items()
            ],
        })
    return {
        "seed_start": _SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "histories_per_condition": seed_count * batch_size,
        "num_fresh_queries": _NUM_QUERIES,
        "key_dim": _KEY_DIM,
        "value_dim": 1,
        "rule_pair_squared_population_gap": 2.0,
        "population_order_invariant_mse_floor": 0.5,
        "adequate_b_mse_threshold": _B_ADEQUATE_MSE,
        "resource_scope": (
            "Persistent tensor storage bytes per history, excluding temporary solve workspace, "
            "allocator overhead, and evaluator inputs. Compute and scratch budgets are unmatched."
        ),
        "worlds": worlds,
    }
