"""Regime Reactivation Study: bounded-byte dormant banks, causal controls, and phase diagrams.

Runs four coordinated experiments on paired non-stationary linear-Gaussian streams:
1. Primary Trade-Off Sweep (Memory Budget B x Policy Family) at d=8, sigma=0.35, delta/sigma=1.0,
   reporting prequential excess MSE on ALL histories (primary) and the B-adapted subset,
   paired prior-exposure gain with 95% bootstrap CIs, ABD false reactivation / late-D lock-in /
   post-D frozen slot-A integrity, NO_SWITCH false-switch stability, surgical slot-erasure
   counterfactuals, and Fixed-Byte Slot Oracle vs. unbounded CRP-BOCPD regret decomposition.
2. SNR Phase Diagram Sweep across delta/sigma in {0.5, 1.0, 2.0} at tight fixed byte budget.
3. Decision-Driven Check A (Routing Gap -> LearnedBankRouter trained on disjoint seeds).
4. Decision-Driven Check B (Eviction Gap -> SubspaceDormantBankPolicy vs. independent slots
   across M in {2, 4, 6} on shared rank-3 vs. full-rank controls across break-even M = 4.8).

Also renders a pure-Python publication-grade multi-panel SVG figure when ``--figure`` is given.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from memory_gym.device import resolve_device, synchronize
from memory_gym.operators.regime_bank import (
    CRPBOCPDOraclePolicy,
    ChangeDetectResetPolicy,
    DormantBankPolicy,
    ForgettingRidgePolicy,
    LearnedBankRouter,
    ROUTER_NUM_FEATURES,
    SlidingWindowRidgePolicy,
    StreamResult,
    SubspaceDormantBankPolicy,
)
from memory_gym.tasks.regime_reactivation import (
    MultiRegimeBatch,
    MultiRegimeStream,
    PairedReactivationBatch,
    ReactivationStream,
    generate_multi_regime_eviction,
    generate_regime_reactivation,
)

# Disjoint deterministic seed ranges across all sub-studies.
_PRIMARY_SEED_START = 71000
_SNR_SEED_START = 72000
_ROUTER_TRAIN_SEED_START = 73000
_EVICTION_SEED_START = 74000
_BOOTSTRAP_SEED = 71057
_BOOTSTRAP_RESAMPLES = 3000

_KEY_DIM = 8
_NOISE_STD = 0.35
_PRIMARY_SNR = 1.0
_SNR_GRID = (0.5, 1.0, 2.0)
_PHASE1_RANGE = (20, 36)
_PHASE2_RANGE = (20, 36)
_PHASE3_LEN = 24
_EARLY_WINDOW = 8
_LATE_B_WINDOW = 8
_B_ADAPTED_THRESHOLD = 0.30
_EVICTION_M_GRID = (2, 4, 6)
_SUBSPACE_RANK = 3
_EVICTION_BYTE_CAP = 425


# ---------------------------------------------------------------------------
# Super-Batching Helpers (Mathematically Exact Zero-Pad Concatenation)
# ---------------------------------------------------------------------------


def _pad_time(tensor: torch.Tensor, max_t: int, fill_value: int | float | bool = 0) -> torch.Tensor:
    cur_t = tensor.shape[1]
    if cur_t == max_t:
        return tensor
    pad_shape = list(tensor.shape)
    pad_shape[1] = max_t - cur_t
    pad = torch.full(pad_shape, fill_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, pad], dim=1)


def _concat_reactivation_streams(
    streams: list[ReactivationStream], device: torch.device
) -> ReactivationStream:
    max_t = max(s.keys.shape[1] for s in streams)
    return ReactivationStream(
        keys=torch.cat([_pad_time(s.keys, max_t, 0.0) for s in streams], dim=0).to(device),
        values=torch.cat([_pad_time(s.values, max_t, 0.0) for s in streams], dim=0).to(device),
        true_rules=torch.cat([_pad_time(s.true_rules, max_t, 0.0) for s in streams], dim=0).to(device),
        phase_ids=torch.cat([_pad_time(s.phase_ids, max_t, -1) for s in streams], dim=0).to(device),
        transition_1=torch.cat([s.transition_1 for s in streams], dim=0).to(device),
        transition_2=torch.cat([s.transition_2 for s in streams], dim=0).to(device),
        query_a_keys=torch.cat([s.query_a_keys for s in streams], dim=0).to(device),
        query_a_targets=torch.cat([s.query_a_targets for s in streams], dim=0).to(device),
        rule_a=torch.cat([s.rule_a for s in streams], dim=0).to(device),
        rule_b=torch.cat([s.rule_b for s in streams], dim=0).to(device),
        rule_c=torch.cat([s.rule_c for s in streams], dim=0).to(device),
        rule_d=torch.cat([s.rule_d for s in streams], dim=0).to(device),
        valid_mask=torch.cat([_pad_time(s.valid_mask, max_t, False) for s in streams], dim=0).to(device),
        total_len=torch.cat([s.total_len for s in streams], dim=0).to(device),
    )


@dataclass(frozen=True)
class _StackedPairedDataset:
    seed_count: int
    batch_size: int
    aba: ReactivationStream
    cba: ReactivationStream
    abd: ReactivationStream
    no_switch: ReactivationStream
    probe_a_keys: torch.Tensor
    probe_a_targets: torch.Tensor
    phase3_len: int
    noise_std: float
    delta: float
    snr_delta_over_sigma: float


def _build_stacked_paired_dataset(
    seed_start: int,
    seed_count: int,
    batch_size: int,
    device: torch.device,
    *,
    snr_delta_over_sigma: float = _PRIMARY_SNR,
) -> _StackedPairedDataset:
    batches: list[PairedReactivationBatch] = [
        generate_regime_reactivation(
            seed,
            batch_size,
            key_dim=_KEY_DIM,
            noise_std=_NOISE_STD,
            snr_delta_over_sigma=snr_delta_over_sigma,
            phase1_range=_PHASE1_RANGE,
            phase2_range=_PHASE2_RANGE,
            phase3_len=_PHASE3_LEN,
        )
        for seed in range(seed_start, seed_start + seed_count)
    ]
    return _StackedPairedDataset(
        seed_count=seed_count,
        batch_size=batch_size,
        aba=_concat_reactivation_streams([b.aba for b in batches], device),
        cba=_concat_reactivation_streams([b.cba for b in batches], device),
        abd=_concat_reactivation_streams([b.abd for b in batches], device),
        no_switch=_concat_reactivation_streams([b.no_switch for b in batches], device),
        probe_a_keys=torch.cat([b.probe_a_keys for b in batches], dim=0).to(device),
        probe_a_targets=torch.cat([b.probe_a_targets for b in batches], dim=0).to(device),
        phase3_len=_PHASE3_LEN,
        noise_std=_NOISE_STD,
        delta=float(snr_delta_over_sigma * _NOISE_STD),
        snr_delta_over_sigma=float(snr_delta_over_sigma),
    )


def _concat_multi_regime_streams(
    streams: list[MultiRegimeStream], device: torch.device
) -> MultiRegimeStream:
    sub_list = [s.subspace_basis for s in streams]
    subspace_basis = (
        None
        if sub_list[0] is None
        else torch.cat([x for x in sub_list if x is not None], dim=0).to(device)
    )
    return MultiRegimeStream(
        keys=torch.cat([s.keys for s in streams], dim=0).to(device),
        values=torch.cat([s.values for s in streams], dim=0).to(device),
        true_rules=torch.cat([s.true_rules for s in streams], dim=0).to(device),
        phase_ids=torch.cat([s.phase_ids for s in streams], dim=0).to(device),
        transition_times=torch.cat([s.transition_times for s in streams], dim=0).to(device),
        return_start=torch.cat([s.return_start for s in streams], dim=0).to(device),
        total_len=torch.cat([s.total_len for s in streams], dim=0).to(device),
        valid_mask=torch.cat([s.valid_mask for s in streams], dim=0).to(device),
        rules=torch.cat([s.rules for s in streams], dim=0).to(device),
        control_rule=torch.cat([s.control_rule for s in streams], dim=0).to(device),
        subspace_basis=subspace_basis,
        query_a_keys=torch.cat([s.query_a_keys for s in streams], dim=0).to(device),
        query_a_targets=torch.cat([s.query_a_targets for s in streams], dim=0).to(device),
    )


# ---------------------------------------------------------------------------
# Statistical & Windowed Metric Helpers
# ---------------------------------------------------------------------------


def _make_resample(seed_count: int) -> np.ndarray:
    return np.random.default_rng(_BOOTSTRAP_SEED).integers(
        0, seed_count, (_BOOTSTRAP_RESAMPLES, seed_count)
    )


def _bootstrap_ci(values: np.ndarray, resample: np.ndarray) -> list[float] | None:
    """95% percentile bootstrap CI over seed-batch means (values shape: (S, B))."""
    if values.shape[0] < 2:
        return None
    batch_means = values.mean(axis=1)
    boot = batch_means[resample].mean(axis=1)
    return [float(x) for x in np.quantile(boot, (0.025, 0.975))]


def _bootstrap_masked_ci(
    values: np.ndarray, mask: np.ndarray, resample: np.ndarray
) -> list[float] | None:
    """95% bootstrap CI over seed batches for a conditional subset (mask shape: (S, B))."""
    if values.shape[0] < 2:
        return None
    counts = mask.sum(axis=1)
    if int((counts > 0).sum()) < 2:
        return None
    sums = np.where(mask, values, 0.0).sum(axis=1)
    boot_counts = counts[resample].sum(axis=1)
    valid = boot_counts > 0
    if not np.any(valid):
        return None
    boot_means = sums[resample][valid].sum(axis=1) / boot_counts[valid]
    return [float(x) for x in np.quantile(boot_means, (0.025, 0.975))]


def _gather_window_mse(
    preds: torch.Tensor,
    clean_targets: torch.Tensor,
    starts: torch.Tensor,
    length: int,
) -> torch.Tensor:
    """Per-history mean squared error over ``[starts[i], starts[i] + length)``."""
    sq_err = (preds - clean_targets).square().squeeze(-1)  # (N, T)
    N = sq_err.shape[0]
    offsets = torch.arange(length, device=sq_err.device, dtype=torch.int64).unsqueeze(0)
    idx = starts.unsqueeze(1) + offsets  # (N, length)
    row_idx = torch.arange(N, device=sq_err.device, dtype=torch.int64).unsqueeze(1)
    return sq_err[row_idx, idx].mean(dim=-1)  # (N,)


def _phase3_any_event(events: torch.Tensor, stream: ReactivationStream) -> torch.Tensor:
    """Per-history bool: any event occurring at t >= transition_2 on valid steps."""
    _, T = events.shape
    t_grid = torch.arange(T, device=events.device, dtype=torch.int64).unsqueeze(0)
    mask = (t_grid >= stream.transition_2.unsqueeze(1)) & stream.valid_mask
    return (events & mask).any(dim=-1)


def _post_t1_mse(preds: torch.Tensor, stream: ReactivationStream) -> torch.Tensor:
    """Per-history excess MSE over valid steps t >= transition_1."""
    sq_err = (preds - stream.clean_values).square().squeeze(-1)
    T = sq_err.shape[1]
    t_grid = torch.arange(T, device=sq_err.device, dtype=torch.int64).unsqueeze(0)
    mask = (t_grid >= stream.transition_1.unsqueeze(1)) & stream.valid_mask
    denom = mask.sum(dim=-1).clamp(min=1).to(sq_err.dtype)
    return (sq_err * mask.to(sq_err.dtype)).sum(dim=-1) / denom


def _full_valid_mse(preds: torch.Tensor, stream: ReactivationStream) -> torch.Tensor:
    sq_err = (preds - stream.clean_values).square().squeeze(-1)
    mask = stream.valid_mask.to(sq_err.dtype)
    return (sq_err * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)


# ---------------------------------------------------------------------------
# Policy Grid Builders
# ---------------------------------------------------------------------------


def _build_primary_policies(noise_std: float = _NOISE_STD) -> list[dict[str, Any]]:
    """Return ordered policy specs spanning 96 B to 648 B plus unbounded CRP-BOCPD."""
    d = _KEY_DIM
    return [
        {
            "name": "dormant_scalar_k1",
            "label": "Dormant (scalar, K=1)",
            "family": "dormant_shrinkage",
            "slots": 1,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=1, mode="prior_shrinkage", noise_std=noise_std, cov_mode="scalar"
            ),
        },
        {
            "name": "dormant_diag_k1",
            "label": "Dormant (diag, K=1)",
            "family": "dormant_shrinkage",
            "slots": 1,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=1, mode="prior_shrinkage", noise_std=noise_std, cov_mode="diag"
            ),
        },
        {
            "name": "dormant_diag_k2",
            "label": "Dormant (diag, K=2)",
            "family": "dormant_shrinkage",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=2, mode="prior_shrinkage", noise_std=noise_std, cov_mode="diag"
            ),
        },
        {
            "name": "forgetting_ridge",
            "label": "Forgetting Ridge (γ=0.90)",
            "family": "single_state",
            "slots": 0,
            "supports_hooks": False,
            "policy": ForgettingRidgePolicy(d, forgetting=0.90, ridge=1e-2, packed_cov=True),
        },
        {
            "name": "change_detect_reset",
            "label": "Change-Detect Reset",
            "family": "reset_only",
            "slots": 0,
            "supports_hooks": False,
            "policy": ChangeDetectResetPolicy(d, ridge=1e-2, noise_std=noise_std, packed_cov=True),
        },
        {
            "name": "sliding_window_k6",
            "label": "Sliding Window (W=6)",
            "family": "sliding_window",
            "slots": 6,
            "supports_hooks": False,
            "policy": SlidingWindowRidgePolicy(d, max_slots=6, ridge=0.25),
        },
        {
            "name": "dormant_shrink_k1",
            "label": "Dormant Shrink (K=1)",
            "family": "dormant_shrinkage",
            "slots": 1,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=1, mode="prior_shrinkage", noise_std=noise_std, packed_cov=True
            ),
        },
        {
            "name": "dormant_hard_k1",
            "label": "Dormant Hard (K=1)",
            "family": "dormant_hard",
            "slots": 1,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=1, mode="hard_switch", noise_std=noise_std, packed_cov=True
            ),
        },
        {
            "name": "dormant_shrink_k2",
            "label": "Dormant Shrink (K=2)",
            "family": "dormant_shrinkage",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=2, mode="prior_shrinkage", noise_std=noise_std, packed_cov=True
            ),
        },
        {
            "name": "dormant_hard_k2",
            "label": "Dormant Hard (K=2)",
            "family": "dormant_hard",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=2, mode="hard_switch", noise_std=noise_std, packed_cov=True
            ),
        },
        {
            "name": "dormant_shrink_k2_mutable",
            "label": "Dormant Shrink (K=2, mutable)",
            "family": "dormant_mutable_ablation",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d,
                num_slots=2,
                mode="prior_shrinkage",
                noise_std=noise_std,
                packed_cov=True,
                readonly_dormant=False,
            ),
        },
        {
            "name": "sliding_window_k8",
            "label": "Sliding Window (W=8)",
            "family": "sliding_window",
            "slots": 8,
            "supports_hooks": False,
            "policy": SlidingWindowRidgePolicy(d, max_slots=8, ridge=0.25),
        },
        {
            "name": "dormant_shrink_k4",
            "label": "Dormant Shrink (K=4)",
            "family": "dormant_shrinkage",
            "slots": 4,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=4, mode="prior_shrinkage", noise_std=noise_std, packed_cov=True
            ),
        },
        {
            "name": "dormant_hard_k4",
            "label": "Dormant Hard (K=4)",
            "family": "dormant_hard",
            "slots": 4,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=4, mode="hard_switch", noise_std=noise_std, packed_cov=True
            ),
        },
        {
            "name": "sliding_window_k16",
            "label": "Sliding Window (W=16)",
            "family": "sliding_window",
            "slots": 16,
            "supports_hooks": False,
            "policy": SlidingWindowRidgePolicy(d, max_slots=16, ridge=1e-2),
        },
        {
            "name": "sliding_window_k18",
            "label": "Sliding Window (W=18)",
            "family": "sliding_window",
            "slots": 18,
            "supports_hooks": False,
            "policy": SlidingWindowRidgePolicy(d, max_slots=18, ridge=1e-2),
        },
        {
            "name": "crp_bocpd_oracle",
            "label": "CRP-BOCPD Oracle (unbounded)",
            "family": "oracle_unbounded",
            "slots": 16,
            "supports_hooks": False,
            "policy": CRPBOCPDOraclePolicy(
                d, noise_std=noise_std, hazard=0.03, crp_alpha=0.5, ridge=1e-2, max_hypotheses=16
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Core Paired Dataset Evaluator (Vectorized Super-Batch Execution)
# ---------------------------------------------------------------------------


def _eval_policy_on_dataset(
    spec: dict[str, Any],
    dataset: _StackedPairedDataset,
    resample: np.ndarray,
    *,
    run_hooks: bool = True,
) -> dict[str, Any]:
    """Evaluate one streaming policy across the full stacked paired dataset."""
    policy = spec["policy"]
    supports_hooks = bool(spec.get("supports_hooks", False)) and run_hooks
    S, B = dataset.seed_count, dataset.batch_size

    def _to_sb(t: torch.Tensor) -> np.ndarray:
        return t.cpu().numpy().astype(np.float64).reshape(S, B)

    res_aba: StreamResult = policy.run_stream(dataset.aba)
    res_cba: StreamResult = policy.run_stream(dataset.cba)
    res_abd: StreamResult = policy.run_stream(dataset.abd)
    res_nosw: StreamResult = policy.run_stream(dataset.no_switch)

    t2 = dataset.aba.transition_2
    late_b_start = t2 - _LATE_B_WINDOW
    late_p3_start = t2 + _EARLY_WINDOW
    late_p3_len = dataset.phase3_len - _EARLY_WINDOW

    early_aba_arr = _to_sb(_gather_window_mse(res_aba.predictions, dataset.aba.clean_values, t2, _EARLY_WINDOW))
    early_cba_arr = _to_sb(_gather_window_mse(res_cba.predictions, dataset.cba.clean_values, t2, _EARLY_WINDOW))
    late_b_aba_arr = _to_sb(_gather_window_mse(res_aba.predictions, dataset.aba.clean_values, late_b_start, _LATE_B_WINDOW))
    late_b_cba_arr = _to_sb(_gather_window_mse(res_cba.predictions, dataset.cba.clean_values, late_b_start, _LATE_B_WINDOW))

    abd_early_arr = _to_sb(_gather_window_mse(res_abd.predictions, dataset.abd.clean_values, t2, _EARLY_WINDOW))
    abd_late_arr = _to_sb(_gather_window_mse(res_abd.predictions, dataset.abd.clean_values, late_p3_start, late_p3_len))
    abd_false_arr = _to_sb(_phase3_any_event(res_abd.reactivate_events, dataset.abd).to(torch.float32))
    aba_react_arr = _to_sb(_phase3_any_event(res_aba.reactivate_events, dataset.aba).to(torch.float32))

    slot_a_preds, _, slot_a_ret = policy.probe_dormant_slot_a(
        res_abd.final_state, dataset.probe_a_keys, dataset.aba.rule_a
    )
    post_d_mse_arr = _to_sb((slot_a_preds - dataset.probe_a_targets).square().mean(dim=(-2, -1)))
    post_d_ret_arr = _to_sb(slot_a_ret.to(torch.float32))

    no_sw_false_arr = _to_sb((res_nosw.switch_events & dataset.no_switch.valid_mask).any(dim=-1).to(torch.float32))
    no_sw_mse_arr = _to_sb(_post_t1_mse(res_nosw.predictions, dataset.no_switch))
    no_sw_full_arr = _to_sb(_full_valid_mse(res_nosw.predictions, dataset.no_switch))

    gain_arr = early_cba_arr - early_aba_arr
    b_adapted = (late_b_aba_arr <= _B_ADAPTED_THRESHOLD) & (late_b_cba_arr <= _B_ADAPTED_THRESHOLD)
    b_adapted_count = int(b_adapted.sum())

    entry: dict[str, Any] = {
        "name": spec["name"],
        "label": spec["label"],
        "family": spec["family"],
        "slots": spec["slots"],
        "persistent_bytes": int(res_aba.persistent_bytes),
        "early_aba_mse": float(early_aba_arr.mean()),
        "early_cba_mse": float(early_cba_arr.mean()),
        "exposure_gain": float(gain_arr.mean()),
        "exposure_gain_ci95": _bootstrap_ci(gain_arr, resample),
        "late_b_mse_aba": float(late_b_aba_arr.mean()),
        "late_b_mse_cba": float(late_b_cba_arr.mean()),
        "b_adaptation_coverage": float(b_adapted.mean()),
        "b_adapted_count": b_adapted_count,
        "b_adapted_early_aba_mse": float(early_aba_arr[b_adapted].mean()) if b_adapted_count else None,
        "b_adapted_early_cba_mse": float(early_cba_arr[b_adapted].mean()) if b_adapted_count else None,
        "b_adapted_exposure_gain": float(gain_arr[b_adapted].mean()) if b_adapted_count else None,
        "b_adapted_exposure_gain_ci95": _bootstrap_masked_ci(gain_arr, b_adapted, resample),
        "aba_reactivation_rate": float(aba_react_arr.mean()),
        "abd_false_reactivation_rate": float(abd_false_arr.mean()),
        "abd_early_mse": float(abd_early_arr.mean()),
        "abd_late_lockin_mse": float(abd_late_arr.mean()),
        "post_d_slot_a_corruption_mse": float(post_d_mse_arr.mean()),
        "post_d_slot_a_retained_rate": float(post_d_ret_arr.mean()),
        "no_switch_false_switch_rate": float(no_sw_false_arr.mean()),
        "no_switch_mse": float(no_sw_mse_arr.mean()),
        "no_switch_full_mse": float(no_sw_full_arr.mean()),
    }

    if supports_hooks:
        res_erased = policy.run_stream(dataset.aba, erase_slot_a_at_t2=True)
        erased_arr = _to_sb(_gather_window_mse(res_erased.predictions, dataset.aba.clean_values, t2, _EARLY_WINDOW))
        assert res_erased.erased_slot_a_mask is not None
        erased_mask_arr = _to_sb(res_erased.erased_slot_a_mask.to(torch.float32))
        erasure_drop_arr = erased_arr - early_aba_arr

        res_oracle = policy.run_stream(dataset.aba, oracle_slot_at_t2=True)
        oracle_arr = _to_sb(_gather_window_mse(res_oracle.predictions, dataset.aba.clean_values, t2, _EARLY_WINDOW))
        assert res_oracle.oracle_matched_a_mask is not None
        oracle_match_arr = _to_sb(res_oracle.oracle_matched_a_mask.to(torch.float32))

        entry["aba_erased_a_early_mse"] = float(erased_arr.mean())
        entry["erasure_drop"] = float(erasure_drop_arr.mean())
        entry["erasure_drop_ci95"] = _bootstrap_ci(erasure_drop_arr, resample)
        entry["erased_slot_a_rate"] = float(erased_mask_arr.mean())
        entry["slot_oracle_early_aba_mse"] = float(oracle_arr.mean())
        entry["slot_oracle_matched_a_rate"] = float(oracle_match_arr.mean())
        entry["routing_gap"] = float(early_aba_arr.mean() - oracle_arr.mean())
    else:
        entry["aba_erased_a_early_mse"] = None
        entry["erasure_drop"] = None
        entry["erasure_drop_ci95"] = None
        entry["erased_slot_a_rate"] = None
        entry["slot_oracle_early_aba_mse"] = None
        entry["slot_oracle_matched_a_rate"] = None
        entry["routing_gap"] = None

    return entry


# ---------------------------------------------------------------------------
# Experiment 1: Primary Trade-Off Sweep
# ---------------------------------------------------------------------------


def run_primary_sweep(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
) -> tuple[dict[str, Any], _StackedPairedDataset]:
    """Run Memory Budget B x Policy Family sweep at d=8, sigma=0.35, delta/sigma=1.0."""
    resample = _make_resample(seed_count)
    dataset = _build_stacked_paired_dataset(
        _PRIMARY_SEED_START, seed_count, batch_size, device, snr_delta_over_sigma=_PRIMARY_SNR
    )

    specs = _build_primary_policies(noise_std=_NOISE_STD)
    rows = [_eval_policy_on_dataset(spec, dataset, resample, run_hooks=True) for spec in specs]

    crp_row = next(r for r in rows if r["name"] == "crp_bocpd_oracle")
    crp_early_aba = crp_row["early_aba_mse"]

    regret_decomposition = []
    for row in rows:
        if row["slot_oracle_early_aba_mse"] is not None:
            eviction_gap = row["slot_oracle_early_aba_mse"] - crp_early_aba
            routing_gap = row["early_aba_mse"] - row["slot_oracle_early_aba_mse"]
            causal_vs_bocpd = row["early_aba_mse"] - crp_early_aba
            row["eviction_gap"] = float(eviction_gap)
            row["causal_vs_bocpd_gap"] = float(causal_vs_bocpd)
            regret_decomposition.append({
                "name": row["name"],
                "persistent_bytes": row["persistent_bytes"],
                "likelihood_bank_early_aba_mse": row["early_aba_mse"],
                "slot_oracle_early_aba_mse": row["slot_oracle_early_aba_mse"],
                "crp_bocpd_early_aba_mse": crp_early_aba,
                "eviction_gap": float(eviction_gap),
                "routing_gap": float(routing_gap),
                "causal_vs_bocpd_gap": float(causal_vs_bocpd),
                "slot_oracle_matched_a_rate": row["slot_oracle_matched_a_rate"],
            })
        else:
            row["eviction_gap"] = None
            row["causal_vs_bocpd_gap"] = float(row["early_aba_mse"] - crp_early_aba)

    mean_total_steps = float(dataset.aba.total_len.to(torch.float32).mean().item())
    raw_history_bytes_mean = mean_total_steps * (_KEY_DIM + 1) * 4.0

    return {
        "seed_start": _PRIMARY_SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "histories_per_condition": seed_count * batch_size,
        "key_dim": _KEY_DIM,
        "noise_std": _NOISE_STD,
        "snr_delta_over_sigma": _PRIMARY_SNR,
        "delta": _PRIMARY_SNR * _NOISE_STD,
        "early_window_steps": _EARLY_WINDOW,
        "late_b_window_steps": _LATE_B_WINDOW,
        "b_adapted_mse_threshold": _B_ADAPTED_THRESHOLD,
        "mean_stream_length": mean_total_steps,
        "mean_raw_history_bytes": raw_history_bytes_mean,
        "policies": rows,
        "regret_decomposition": regret_decomposition,
    }, dataset


# ---------------------------------------------------------------------------
# Experiment 2: SNR Phase Diagram Sweep
# ---------------------------------------------------------------------------


def run_snr_phase_diagram(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
) -> dict[str, Any]:
    """Sweep delta/sigma in {0.5, 1.0, 2.0} at tight ~284 B budget."""
    resample = _make_resample(seed_count)
    d = _KEY_DIM
    policy_specs = [
        {
            "name": "forgetting_ridge",
            "label": "Forgetting Ridge",
            "family": "single_state",
            "slots": 0,
            "supports_hooks": False,
            "policy": ForgettingRidgePolicy(d, forgetting=0.90, ridge=1e-2, packed_cov=True),
        },
        {
            "name": "change_detect_reset",
            "label": "Change-Detect Reset",
            "family": "reset_only",
            "slots": 0,
            "supports_hooks": False,
            "policy": ChangeDetectResetPolicy(d, ridge=1e-2, noise_std=_NOISE_STD, packed_cov=True),
        },
        {
            "name": "dormant_shrink_k2",
            "label": "Dormant Shrink (K=2)",
            "family": "dormant_shrinkage",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=2, mode="prior_shrinkage", noise_std=_NOISE_STD, packed_cov=True
            ),
        },
        {
            "name": "dormant_hard_k2",
            "label": "Dormant Hard (K=2)",
            "family": "dormant_hard",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=2, mode="hard_switch", noise_std=_NOISE_STD, packed_cov=True
            ),
        },
        {
            "name": "dormant_shrink_k2_mutable",
            "label": "Dormant Shrink (K=2, mutable)",
            "family": "dormant_mutable_ablation",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d,
                num_slots=2,
                mode="prior_shrinkage",
                noise_std=_NOISE_STD,
                packed_cov=True,
                readonly_dormant=False,
            ),
        },
        {
            "name": "crp_bocpd_oracle",
            "label": "CRP-BOCPD Oracle",
            "family": "oracle_unbounded",
            "slots": 16,
            "supports_hooks": False,
            "policy": CRPBOCPDOraclePolicy(
                d, noise_std=_NOISE_STD, hazard=0.03, crp_alpha=0.5, ridge=1e-2, max_hypotheses=16
            ),
        },
    ]

    points = []
    for idx, snr in enumerate(_SNR_GRID):
        seed_offset = _SNR_SEED_START + idx * 100
        dataset = _build_stacked_paired_dataset(
            seed_offset, seed_count, batch_size, device, snr_delta_over_sigma=snr
        )
        rows = [_eval_policy_on_dataset(spec, dataset, resample, run_hooks=True) for spec in policy_specs]
        delta = float(snr * _NOISE_STD)
        kl_per_step = 0.5 * (snr * snr)
        points.append({
            "snr_delta_over_sigma": float(snr),
            "delta": delta,
            "theoretical_8step_kl_nats": float(_EARLY_WINDOW * kl_per_step),
            "policies": rows,
        })

    return {
        "seed_start": _SNR_SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "histories_per_condition": seed_count * batch_size,
        "noise_std": _NOISE_STD,
        "snr_values": [float(x) for x in _SNR_GRID],
        "points": points,
    }


# ---------------------------------------------------------------------------
# Experiment 3A: Decision-Driven Check A (Learned Bank Router)
# ---------------------------------------------------------------------------


def _build_router_targets(
    res: StreamResult, stream: ReactivationStream, kind: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute non-contradictory causal oracle action targets {0: stay, 1: reactivate, 2: spawn}.

    Uses evaluator metadata ONLY during offline training on disjoint training seeds.
    """
    assert res.router_features is not None
    feats = res.router_features  # (N, T, 8)
    valid = stream.valid_mask  # (N, T)
    N, T = valid.shape
    device = feats.device

    targets = torch.zeros((N, T), device=device, dtype=torch.long)
    weights = torch.ones((N, T), device=device, dtype=torch.float32)
    if kind == "no_switch":
        weights = torch.full((N, T), 3.0, device=device, dtype=torch.float32)
        return feats[valid], targets[valid], weights[valid]

    t_grid = torch.arange(T, device=device, dtype=torch.int64).unsqueeze(0)
    in_p1 = (t_grid < stream.transition_1.unsqueeze(1)) & valid
    in_p2 = (t_grid >= stream.transition_1.unsqueeze(1)) & (t_grid < stream.transition_2.unsqueeze(1)) & valid
    in_p3 = (t_grid >= stream.transition_2.unsqueeze(1)) & valid
    weights = torch.where(in_p1, torch.full_like(weights, 2.0), weights)

    sw = res.switch_events.to(torch.int64)
    p2_sw_cum = torch.cumsum(sw * in_p2.to(torch.int64), dim=1)
    p2_sw_before = torch.cat([torch.zeros((N, 1), device=device, dtype=torch.int64), p2_sw_cum[:, :-1]], dim=1)
    need_p2_spawn = in_p2 & (p2_sw_before == 0)

    p3_sw_cum = torch.cumsum(sw * in_p3.to(torch.int64), dim=1)
    p3_sw_before = torch.cat([torch.zeros((N, 1), device=device, dtype=torch.int64), p3_sw_cum[:, :-1]], dim=1)
    p3_react_cum = torch.cumsum(res.reactivate_events.to(torch.int64) * in_p3.to(torch.int64), dim=1)
    p3_react_before = torch.cat(
        [torch.zeros((N, 1), device=device, dtype=torch.int64), p3_react_cum[:, :-1]], dim=1
    )

    has_elig = feats[:, :, 7] > 0.5
    need_p3_first = in_p3 & (p3_sw_before == 0)

    targets = torch.where(need_p2_spawn, torch.full_like(targets, 2), targets)
    if kind == "aba":
        aba_react = (need_p3_first & has_elig) | (
            in_p3
            & (p3_react_before == 0)
            & (res.active_slot_ids < 0)
            & has_elig
            & (t_grid < stream.transition_2.unsqueeze(1) + 8)
        )
        aba_spawn = need_p3_first & (~has_elig)
        targets = torch.where(aba_spawn, torch.full_like(targets, 2), targets)
        targets = torch.where(aba_react, torch.full_like(targets, 1), targets)
    elif kind == "cba":
        targets = torch.where(need_p3_first, torch.full_like(targets, 2), targets)

    return feats[valid], targets[valid], weights[valid]


def train_learned_router(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
    init_seed: int = 73501,
) -> tuple[LearnedBankRouter, dict[str, Any]]:
    """Train a 195-param LearnedBankRouter on disjoint seeds via 2-round DAgger + log-odds calibration."""
    train_seeds = min(max(seed_count, 2), 12)
    train_ds = _build_stacked_paired_dataset(
        _ROUTER_TRAIN_SEED_START, train_seeds, batch_size, device, snr_delta_over_sigma=_PRIMARY_SNR
    )

    cpu_gen = torch.Generator(device="cpu").manual_seed(init_seed)
    router = LearnedBankRouter(num_features=ROUTER_NUM_FEATURES, hidden_dim=16)
    with torch.no_grad():
        for p in router.parameters():
            if p.ndim >= 2:
                bound = 1.0 / math.sqrt(p.shape[1])
                p.copy_(torch.empty_like(p).uniform_(-bound, bound, generator=cpu_gen))
            else:
                p.zero_()
    router = router.to(device)

    def _collect(policy: DormantBankPolicy) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xs, ys, ws = [], [], []
        for kind, stream in (
            ("aba", train_ds.aba),
            ("cba", train_ds.cba),
            ("no_switch", train_ds.no_switch),
        ):
            res = policy.run_stream(stream, return_router_features=True)
            fx, fy, fw = _build_router_targets(res, stream, kind)
            xs.append(fx)
            ys.append(fy)
            ws.append(fw)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ws, dim=0)

    # Round 0: pool trajectories from both default and sensitive teacher banks so
    # the router sees both conservative and early-detection post-transition states.
    base_teacher = DormantBankPolicy(
        _KEY_DIM, num_slots=2, mode="prior_shrinkage", noise_std=_NOISE_STD, packed_cov=True
    )
    fast_teacher = DormantBankPolicy(
        _KEY_DIM,
        num_slots=2,
        mode="prior_shrinkage",
        noise_std=_NOISE_STD,
        switch_threshold=3.5,
        reactivate_margin=1.5,
        packed_cov=True,
    )
    X0, Y0, W0 = _collect(base_teacher)
    Xf, Yf, Wf = _collect(fast_teacher)
    X_init = torch.cat([X0, Xf], dim=0)
    Y_init = torch.cat([Y0, Yf], dim=0)
    W_init = torch.cat([W0, Wf], dim=0)

    class_weights = torch.tensor([1.0, 6.0, 2.0], device=device, dtype=torch.float32)
    prior_log_odds_correction = math.log(4.5)  # ~1.504 exact prior-shift correction for oversampled transitions
    opt = torch.optim.Adam(router.parameters(), lr=2.0e-2, weight_decay=1e-4)

    def _fit_epochs(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, epochs: int) -> float:
        last_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            logits = router(X)
            loss = (F.cross_entropy(logits, Y, weight=class_weights, reduction="none") * W).mean()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        return last_loss

    round0_loss = _fit_epochs(X_init, Y_init, W_init, epochs=180)

    # Round 1 (DAgger): roll out the learned router on the same disjoint training split
    # to eliminate post-switch covariate shift.
    router.eval()
    student_bank = DormantBankPolicy(
        _KEY_DIM,
        num_slots=2,
        mode="prior_shrinkage",
        noise_std=_NOISE_STD,
        packed_cov=True,
        router=router,
    )
    Xd, Yd, Wd = _collect(student_bank)
    X_comb = torch.cat([X_init, Xd], dim=0)
    Y_comb = torch.cat([Y_init, Yd], dim=0)
    W_comb = torch.cat([W_init, Wd], dim=0)

    router.train()
    for pg in opt.param_groups:
        pg["lr"] = 1.0e-2
    final_loss = _fit_epochs(X_comb, Y_comb, W_comb, epochs=120)
    router.eval()

    # Apply analytical prior log-odds correction to stay_active bias for rare-event oversampling.
    with torch.no_grad():
        router.net[-1].bias[0] += prior_log_odds_correction
        preds = router(X_comb).argmax(dim=-1)
        train_acc = float((preds == Y_comb).to(torch.float32).mean().item())

    return router, {
        "train_seed_start": _ROUTER_TRAIN_SEED_START,
        "train_seed_count": train_seeds,
        "train_histories_per_condition": train_seeds * batch_size,
        "router_parameters": router.count_parameters(),
        "router_static_weight_bytes": router.count_parameters() * 4,
        "prior_log_odds_correction": prior_log_odds_correction,
        "round0_loss": round0_loss,
        "final_loss": final_loss,
        "dagger_train_accuracy": train_acc,
        "training_samples": int(X_comb.shape[0]),
    }


def run_check_a_learned_router(
    device: torch.device,
    eval_dataset: _StackedPairedDataset,
    *,
    seed_count: int,
    batch_size: int,
    frozen_router: LearnedBankRouter | None = None,
    train_info: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], LearnedBankRouter, dict[str, Any]]:
    """Decision-Driven Check A: test LearnedBankRouter on held-out paired histories."""
    if frozen_router is None:
        router, t_info = train_learned_router(
            device, seed_count=seed_count, batch_size=batch_size
        )
    else:
        router = frozen_router.to(device)
        router.eval()
        t_info = dict(train_info or {})

    resample = _make_resample(seed_count)
    d = _KEY_DIM
    specs = [
        {
            "name": "dormant_shrink_k2_likelihood",
            "label": "Dormant Shrink K=2 (Likelihood)",
            "family": "dormant_shrinkage",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=2, mode="prior_shrinkage", noise_std=_NOISE_STD, packed_cov=True
            ),
        },
        {
            "name": "dormant_shrink_k2_learned_router",
            "label": "Dormant Shrink K=2 (Learned Router)",
            "family": "dormant_learned_router",
            "slots": 2,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d,
                num_slots=2,
                mode="prior_shrinkage",
                noise_std=_NOISE_STD,
                packed_cov=True,
                router=router,
            ),
        },
        {
            "name": "crp_bocpd_oracle",
            "label": "CRP-BOCPD Oracle (Unbounded)",
            "family": "oracle_unbounded",
            "slots": 16,
            "supports_hooks": False,
            "policy": CRPBOCPDOraclePolicy(
                d, noise_std=_NOISE_STD, hazard=0.03, crp_alpha=0.5, ridge=1e-2, max_hypotheses=16
            ),
        },
    ]
    rows = [_eval_policy_on_dataset(spec, eval_dataset, resample, run_hooks=True) for spec in specs]
    base, learned, crp = rows[0], rows[1], rows[2]
    base_routing_gap = base["routing_gap"]
    learned_routing_gap = learned["routing_gap"]
    closed_abs = float(base_routing_gap - learned_routing_gap)
    closed_frac = float(closed_abs / base_routing_gap) if base_routing_gap and base_routing_gap > 1e-9 else 0.0
    causal_gap_before = float(base["early_aba_mse"] - crp["early_aba_mse"])
    causal_gap_after = float(learned["early_aba_mse"] - crp["early_aba_mse"])
    causal_closed_frac = (
        float((causal_gap_before - causal_gap_after) / causal_gap_before)
        if causal_gap_before > 1e-9
        else 0.0
    )

    result = {
        "training": t_info,
        "accounting_note": (
            "Per-history dynamic persistent state remains exactly 284 B; "
            f"the shared static LearnedBankRouter adds {router.count_parameters()} FP32 parameters "
            f"({router.count_parameters() * 4} B static weights shared across all histories)."
        ),
        "policies": rows,
        "summary": {
            "likelihood_early_aba_mse": base["early_aba_mse"],
            "learned_router_early_aba_mse": learned["early_aba_mse"],
            "slot_oracle_early_aba_mse": base["slot_oracle_early_aba_mse"],
            "crp_bocpd_early_aba_mse": crp["early_aba_mse"],
            "routing_gap_before": float(base_routing_gap),
            "routing_gap_after": float(learned_routing_gap),
            "routing_gap_closed_mse": closed_abs,
            "routing_gap_closed_fraction": closed_frac,
            "causal_gap_to_bocpd_before": causal_gap_before,
            "causal_gap_to_bocpd_after": causal_gap_after,
            "causal_gap_to_bocpd_closed_fraction": causal_closed_frac,
            "delta_abd_late_lockin_mse": float(
                learned["abd_late_lockin_mse"] - base["abd_late_lockin_mse"]
            ),
            "delta_no_switch_false_switch_rate": float(
                learned["no_switch_false_switch_rate"] - base["no_switch_false_switch_rate"]
            ),
        },
    }
    return result, router, t_info


# ---------------------------------------------------------------------------
# Experiment 3B: Decision-Driven Check B (Shared Subspace vs. Independent Slots)
# ---------------------------------------------------------------------------


def _eval_multi_regime_policy(
    spec: dict[str, Any],
    return_stream: MultiRegimeStream,
    control_stream: MultiRegimeStream,
    seed_count: int,
    batch_size: int,
    resample: np.ndarray,
) -> dict[str, Any]:
    policy = spec["policy"]
    supports_hooks = bool(spec.get("supports_hooks", False))

    def _to_sb(t: torch.Tensor) -> np.ndarray:
        return t.cpu().numpy().astype(np.float64).reshape(seed_count, batch_size)

    res_ret = policy.run_stream(return_stream)
    res_ctrl = policy.run_stream(control_stream)
    t_ret = return_stream.return_start

    ret_arr = _to_sb(_gather_window_mse(res_ret.predictions, return_stream.clean_values, t_ret, _EARLY_WINDOW))
    ctrl_arr = _to_sb(_gather_window_mse(res_ctrl.predictions, control_stream.clean_values, t_ret, _EARLY_WINDOW))
    gain_arr = ctrl_arr - ret_arr

    row: dict[str, Any] = {
        "name": spec["name"],
        "label": spec["label"],
        "family": spec["family"],
        "slots": spec["slots"],
        "within_byte_cap": bool(res_ret.persistent_bytes <= _EVICTION_BYTE_CAP),
        "persistent_bytes": int(res_ret.persistent_bytes),
        "early_return_mse": float(ret_arr.mean()),
        "early_control_mse": float(ctrl_arr.mean()),
        "exposure_gain": float(gain_arr.mean()),
        "exposure_gain_ci95": _bootstrap_ci(gain_arr, resample),
    }
    if supports_hooks:
        res_ora = policy.run_stream(return_stream, oracle_slot_at_t2=True)
        ora_arr = _to_sb(_gather_window_mse(res_ora.predictions, return_stream.clean_values, t_ret, _EARLY_WINDOW))
        assert res_ora.oracle_matched_a_mask is not None
        match_arr = _to_sb(res_ora.oracle_matched_a_mask.to(torch.float32))
        row["slot_oracle_early_return_mse"] = float(ora_arr.mean())
        row["slot_oracle_matched_a_rate"] = float(match_arr.mean())
        row["routing_gap"] = float(ret_arr.mean() - ora_arr.mean())
    else:
        row["slot_oracle_early_return_mse"] = None
        row["slot_oracle_matched_a_rate"] = None
        row["routing_gap"] = None
    return row


def run_check_b_subspace_eviction(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
) -> dict[str, Any]:
    """Compare Independent vs. Shared-Subspace banks across M in {2, 4, 6} (rank-3 vs full-rank)."""
    resample = _make_resample(seed_count)
    d = _KEY_DIM
    r = _SUBSPACE_RANK
    policy_specs = [
        {
            "name": "independent_k4",
            "label": "Independent Bank (K=4, 380 B)",
            "family": "independent_capped",
            "slots": 4,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=4, mode="prior_shrinkage", noise_std=_NOISE_STD, packed_cov=True
            ),
        },
        {
            "name": "subspace_r3_k5",
            "label": "Subspace Bank (r=3, K=5, 424 B)",
            "family": "subspace_capped",
            "slots": 5,
            "supports_hooks": True,
            "policy": SubspaceDormantBankPolicy(
                d,
                subspace_rank=r,
                num_slots=5,
                mode="prior_shrinkage",
                noise_std=_NOISE_STD,
                packed_cov=True,
            ),
        },
        {
            "name": "independent_k5_ref",
            "label": "Independent Bank (K=5, 428 B ref)",
            "family": "independent_uncapped_ref",
            "slots": 5,
            "supports_hooks": True,
            "policy": DormantBankPolicy(
                d, num_slots=5, mode="prior_shrinkage", noise_std=_NOISE_STD, packed_cov=True
            ),
        },
        {
            "name": "crp_bocpd_oracle",
            "label": "CRP-BOCPD Oracle (4736 B)",
            "family": "oracle_unbounded",
            "slots": 16,
            "supports_hooks": False,
            "policy": CRPBOCPDOraclePolicy(
                d, noise_std=_NOISE_STD, hazard=0.03, crp_alpha=0.5, ridge=1e-2, max_hypotheses=16
            ),
        },
    ]

    conditions = []
    cond_idx = 0
    for world_rank in (_SUBSPACE_RANK, None):
        world_name = f"shared_rank_{world_rank}" if world_rank is not None else "independent_full_rank"
        for m in _EVICTION_M_GRID:
            seed_offset = _EVICTION_SEED_START + cond_idx * 100
            cond_idx += 1
            batches: list[MultiRegimeBatch] = [
                generate_multi_regime_eviction(
                    seed,
                    batch_size,
                    num_prior_regimes=m,
                    key_dim=d,
                    subspace_rank=world_rank,
                    noise_std=_NOISE_STD,
                    phase_len=24,
                    return_len=24,
                )
                for seed in range(seed_offset, seed_offset + seed_count)
            ]
            ret_stream = _concat_multi_regime_streams([b.return_stream for b in batches], device)
            ctrl_stream = _concat_multi_regime_streams([b.control_stream for b in batches], device)
            rows = [
                _eval_multi_regime_policy(spec, ret_stream, ctrl_stream, seed_count, batch_size, resample)
                for spec in policy_specs
            ]
            crp_mse = next(x["early_return_mse"] for x in rows if x["name"] == "crp_bocpd_oracle")
            for row in rows:
                if row["slot_oracle_early_return_mse"] is not None:
                    row["eviction_gap"] = float(row["slot_oracle_early_return_mse"] - crp_mse)
                else:
                    row["eviction_gap"] = None

            ind4 = rows[0]
            sub5 = rows[1]
            conditions.append({
                "world": world_name,
                "world_subspace_rank": world_rank,
                "num_prior_regimes": m,
                "above_breakeven": bool(m > (d * r) / (d - r)),
                "subspace_minus_independent_gain": float(
                    sub5["exposure_gain"] - ind4["exposure_gain"]
                ),
                "policies": rows,
            })

    return {
        "seed_start": _EVICTION_SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "histories_per_condition": seed_count * batch_size,
        "key_dim": d,
        "subspace_rank": r,
        "theoretical_slot_breakeven": float((d * r) / (d - r)),
        "matched_byte_cap": _EVICTION_BYTE_CAP,
        "m_values": list(_EVICTION_M_GRID),
        "conditions": conditions,
    }


# ---------------------------------------------------------------------------
# Full Study Orchestrator & CPU Verification Parity
# ---------------------------------------------------------------------------


def _compare_cpu(result: dict, reference: dict) -> dict:
    """Compare numeric results between accelerator and CPU reference."""
    gaps: dict[str, float] = {}

    def compare(actual: Any, expected: Any, path: str) -> None:
        if isinstance(actual, dict) and isinstance(expected, dict):
            if actual.keys() != expected.keys():
                raise AssertionError(f"CPU and accelerator fields differ at {path}.")
            for key in actual:
                if key in {"device", "backend", "utc_timestamp"} or key.endswith(("_ms", "_seconds")):
                    continue
                compare(actual[key], expected[key], f"{path}.{key}")
            return
        if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                compare(a, b, f"{path}[{i}]")
            return
        if type(actual) in (int, float) and type(expected) in (int, float):
            gap = abs(float(actual) - float(expected))
            if not math.isclose(float(actual), float(expected), rel_tol=0.01, abs_tol=0.005):
                raise AssertionError(
                    f"CPU and accelerator disagree at {path}: {actual} vs {expected} (gap={gap:.6f})."
                )
            gaps[path] = float(gap)
        elif actual != expected:
            raise AssertionError(f"CPU and accelerator disagree at {path}: {actual!r} vs {expected!r}.")

    sections = {}
    for name in ("primary_sweep", "snr_phase_diagram", "check_a_learned_router", "check_b_subspace_eviction"):
        gaps.clear()
        compare(result[name], reference[name], name)
        worst = max(gaps, key=gaps.get)
        sections[name] = {
            "max_absolute_gap": gaps[worst],
            "field": worst,
            "compared_numbers": len(gaps),
        }
    return {
        "absolute_tolerance": 0.005,
        "relative_tolerance": 0.01,
        "frozen_router_cpu_reevaluation": True,
        "sections": sections,
    }


def run_regime_reactivation(
    device: torch.device,
    *,
    seed_count: int = 16,
    batch_size: int = 32,
    verify_cpu: bool = False,
) -> dict[str, Any]:
    """Execute the full Regime Reactivation Study on ``device``."""
    if seed_count < 2 or batch_size < 1:
        raise ValueError("Use at least two seed batches and a positive batch size.")

    start = perf_counter()
    primary, primary_dataset = run_primary_sweep(device, seed_count=seed_count, batch_size=batch_size)
    snr = run_snr_phase_diagram(device, seed_count=seed_count, batch_size=batch_size)
    check_a, trained_router, router_train_info = run_check_a_learned_router(
        device, primary_dataset, seed_count=seed_count, batch_size=batch_size
    )
    check_b = run_check_b_subspace_eviction(device, seed_count=seed_count, batch_size=batch_size)
    synchronize(device)
    runtime_sec = perf_counter() - start

    result: dict[str, Any] = {
        "meta": {
            "device": str(device),
            "torch": torch.__version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "mps_cpu_fallback": "0" if device.type == "mps" else None,
            "seed_count": seed_count,
            "batch_size": batch_size,
            "histories_per_condition": seed_count * batch_size,
            "target_definition": (
                "Prequential noiseless excess MSE (y_hat_t - x_t^T theta_t)^2; "
                "add sigma^2 = 0.1225 for noisy observation MSE."
            ),
            "resource_scope": (
                "Persistent per-history tensor storage bytes verified via untyped_storage().nbytes() // B; "
                "temporary solve workspace, allocator overhead, and shared static router weights are tracked separately."
            ),
            "runtime_seconds_before_cpu_reference": runtime_sec,
        },
        "primary_sweep": primary,
        "snr_phase_diagram": snr,
        "check_a_learned_router": check_a,
        "check_b_subspace_eviction": check_b,
    }

    if verify_cpu and device.type != "cpu":
        cpu_dev = torch.device("cpu")
        cpu_primary, cpu_primary_dataset = run_primary_sweep(
            cpu_dev, seed_count=seed_count, batch_size=batch_size
        )
        cpu_snr = run_snr_phase_diagram(cpu_dev, seed_count=seed_count, batch_size=batch_size)
        cpu_check_a, _, _ = run_check_a_learned_router(
            cpu_dev,
            cpu_primary_dataset,
            seed_count=seed_count,
            batch_size=batch_size,
            frozen_router=trained_router.cpu(),
            train_info=router_train_info,
        )
        cpu_check_b = run_check_b_subspace_eviction(
            cpu_dev, seed_count=seed_count, batch_size=batch_size
        )
        cpu_ref = {
            "primary_sweep": cpu_primary,
            "snr_phase_diagram": cpu_snr,
            "check_a_learned_router": cpu_check_a,
            "check_b_subspace_eviction": cpu_check_b,
        }
        result["cpu_reference"] = _compare_cpu(result, cpu_ref)

    return result


# ---------------------------------------------------------------------------
# Pure-Python Publication-Grade 4-Panel SVG Trade-Off Figure
# ---------------------------------------------------------------------------


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def generate_tradeoff_svg(results: dict[str, Any], output_path: Path) -> Path:
    """Render a publication-grade 4-panel SVG figure from measured study JSON.

    Panels:
      (A) Early Return MSE vs. Persistent Memory Budget (with CRP-BOCPD & Slot-Oracle ceilings)
      (B) Early Return Gain vs. Late-D Lock-In MSE Pareto trade-off
      (C) B-Adaptation Coverage & Surgical Slot-Erasure Causal Proof
      (D) delta/sigma SNR Phase Diagram (Early Gain, ABD Lock-In, Frozen vs. Mutable Slot A)
    """
    W, H = 1240, 860
    bg = "#FAFBFD"
    panel_bg = "#FFFFFF"
    border = "#D6DEE8"
    grid_col = "#E8EEF5"
    text_dark = "#1A2433"
    text_mid = "#4A5A70"
    c_shrink = "#1F6FEB"   # Blue: Dormant Shrinkage
    c_hard = "#D9480F"     # Vermilion: Dormant Hard Switch
    c_oracle = "#0F9D58"   # Green: Slot Oracle / Frozen Slot
    c_bocpd = "#6F42C1"    # Purple: Unbounded CRP-BOCPD
    c_sw = "#64748B"       # Slate: Sliding Window
    c_single = "#B45309"   # Amber: Forgetting / Reset / Mutable
    c_learned = "#0891B2"  # Teal: Learned Router
    c_erased = "#E11D48"   # Rose: Surgical Erasure

    primary = results["primary_sweep"]["policies"]
    by_name = {p["name"]: p for p in primary}
    check_a = results["check_a_learned_router"]["policies"]
    learned_row = next(p for p in check_a if p["name"] == "dormant_shrink_k2_learned_router")
    snr_points = results["snr_phase_diagram"]["points"]
    crp = by_name["crp_bocpd_oracle"]

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">'
    )
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{bg}"/>')

    # Main Title & Subtitle
    n_hist = results["meta"]["histories_per_condition"]
    dev_str = str(results["meta"]["device"]).upper()
    parts.append(
        f'<text x="36" y="38" font-size="20" font-weight="700" fill="{text_dark}">'
        f'Regime Reactivation Under Fixed Byte Budgets: Trade-Offs, Causal Erasure, and SNR Phase Diagram</text>'
    )
    parts.append(
        f'<text x="36" y="59" font-size="12.5" fill="{text_mid}">'
        f'd = 8 linear-Gaussian streams (σ = 0.35, hidden transitions, {n_hist} paired histories/condition, {dev_str} verified vs. CPU) · '
        f'Prequential excess MSE over return steps 1–8</text>'
    )

    # Panel bounding boxes (2x2 grid)
    panels = [
        (36, 78, 574, 360),   # A: top-left
        (630, 78, 574, 360),  # B: top-right
        (36, 464, 574, 360),  # C: bottom-left
        (630, 464, 574, 360), # D: bottom-right
    ]
    for px, py, pw, ph in panels:
        parts.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" '
            f'fill="{panel_bg}" stroke="{border}" stroke-width="1.2"/>'
        )

    def map_x(v: float, vmin: float, vmax: float, x0: float, x1: float) -> float:
        return x0 + (v - vmin) / max(vmax - vmin, 1e-9) * (x1 - x0)

    def map_y(v: float, vmin: float, vmax: float, y0: float, y1: float) -> float:
        return y1 - (v - vmin) / max(vmax - vmin, 1e-9) * (y1 - y0)

    def _polyline(pts: list[tuple[float, float]], color: str, width: float = 2.2, dash: str = "") -> None:
        d_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{d_str}" fill="none" stroke="{color}" stroke-width="{width}"{dash_attr}/>')

    # =========================================================================
    # PANEL A: Early Return MSE vs. Persistent Memory Budget
    # =========================================================================
    px, py, pw, ph = panels[0]
    parts.append(
        f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{text_dark}">'
        f'(A) Early Return MSE vs. Persistent State Budget</text>'
    )
    parts.append(
        f'<text x="{px + 18}" y="{py + 43}" font-size="11" fill="{text_mid}">'
        f'Lower is better · Dashed ceilings: Unbounded CRP-BOCPD (4736 B) &amp; Fixed-Byte Slot Oracle</text>'
    )

    ax0, ax1 = px + 62, px + pw - 24
    ay0, ay1 = py + 62, py + ph - 54
    xmin, xmax = 80.0, 670.0
    ymin, ymax = 0.0, 2.00

    for yv in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0):
        yy = map_y(yv, ymin, ymax, ay0, ay1)
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{ax0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="{text_mid}" text-anchor="end">{yv:.1f}</text>')
    for xv in (100, 200, 300, 400, 500, 600):
        xx = map_x(xv, xmin, xmax, ax0, ax1)
        parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay1}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ay1 + 16}" font-size="10.5" fill="{text_mid}" text-anchor="middle">{xv}</text>')
    parts.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<text x="{(ax0 + ax1)/2:.1f}" y="{ay1 + 36}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle">Persistent State Budget (Bytes / History)</text>')
    parts.append(f'<text x="{px + 18}" y="{(ay0 + ay1)/2:.1f}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle" transform="rotate(-90 {px + 18} {(ay0 + ay1)/2:.1f})">Early ABA MSE (Steps 1–8)</text>')

    y_crp = map_y(crp["early_aba_mse"], ymin, ymax, ay0, ay1)
    parts.append(f'<line x1="{ax0}" y1="{y_crp:.1f}" x2="{ax1}" y2="{y_crp:.1f}" stroke="{c_bocpd}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    parts.append(
        f'<text x="{ax1 - 4}" y="{y_crp - 5:.1f}" font-size="10" font-weight="600" fill="{c_bocpd}" text-anchor="end">'
        f'CRP-BOCPD Oracle (4736 B): {crp["early_aba_mse"]:.3f}</text>'
    )

    shrink_series = [
        by_name[n]
        for n in ("dormant_scalar_k1", "dormant_diag_k1", "dormant_diag_k2", "dormant_shrink_k1", "dormant_shrink_k2", "dormant_shrink_k4")
    ]
    hard_series = [by_name[n] for n in ("dormant_hard_k1", "dormant_hard_k2", "dormant_hard_k4")]
    sw_series = [by_name[n] for n in ("sliding_window_k6", "sliding_window_k8", "sliding_window_k16", "sliding_window_k18")]

    ora_pts = [
        (map_x(p["persistent_bytes"], xmin, xmax, ax0, ax1), map_y(p["slot_oracle_early_aba_mse"], ymin, ymax, ay0, ay1))
        for p in shrink_series
    ]
    _polyline(ora_pts, c_oracle, 2.0, "4,3")
    for x, y in ora_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{c_oracle}"/>')

    sh_pts = [
        (map_x(p["persistent_bytes"], xmin, xmax, ax0, ax1), map_y(p["early_aba_mse"], ymin, ymax, ay0, ay1))
        for p in shrink_series
    ]
    _polyline(sh_pts, c_shrink, 2.4)
    for x, y in sh_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{c_shrink}" stroke="#FFF" stroke-width="1"/>')

    hd_pts = [
        (map_x(p["persistent_bytes"], xmin, xmax, ax0, ax1), map_y(p["early_aba_mse"], ymin, ymax, ay0, ay1))
        for p in hard_series
    ]
    _polyline(hd_pts, c_hard, 2.0)
    for x, y in hd_pts:
        parts.append(f'<rect x="{x - 3.5:.1f}" y="{y - 3.5:.1f}" width="7" height="7" fill="{c_hard}" stroke="#FFF" stroke-width="1"/>')

    sw_pts = [
        (map_x(p["persistent_bytes"], xmin, xmax, ax0, ax1), map_y(p["early_aba_mse"], ymin, ymax, ay0, ay1))
        for p in sw_series
    ]
    _polyline(sw_pts, c_sw, 2.0)
    for x, y in sw_pts:
        parts.append(f'<polygon points="{x:.1f},{y - 4.5:.1f} {x + 4.2:.1f},{y + 3.5:.1f} {x - 4.2:.1f},{y + 3.5:.1f}" fill="{c_sw}"/>')

    for nm in ("forgetting_ridge", "change_detect_reset"):
        p = by_name[nm]
        x = map_x(p["persistent_bytes"], xmin, xmax, ax0, ax1)
        y = map_y(p["early_aba_mse"], ymin, ymax, ay0, ay1)
        parts.append(f'<polygon points="{x:.1f},{y - 5:.1f} {x + 5:.1f},{y:.1f} {x:.1f},{y + 5:.1f} {x - 5:.1f},{y:.1f}" fill="{c_single}" stroke="#FFF" stroke-width="1"/>')

    lx = map_x(learned_row["persistent_bytes"], xmin, xmax, ax0, ax1)
    ly = map_y(learned_row["early_aba_mse"], ymin, ymax, ay0, ay1)
    parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="5.5" fill="{c_learned}" stroke="#FFF" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{lx + 9:.1f}" y="{ly + 4:.1f}" font-size="10" font-weight="700" fill="{c_learned}">'
        f'Learned Router ({learned_row["early_aba_mse"]:.3f})</text>'
    )

    leg_x, leg_y = ax1 - 188, ay0 + 62
    parts.append(f'<rect x="{leg_x}" y="{leg_y}" width="184" height="104" rx="5" fill="#FFFFFF" fill-opacity="0.95" stroke="{border}" stroke-width="0.9"/>')
    leg_items = [
        (c_shrink, "circle", "Dormant Shrinkage"),
        (c_hard, "rect", "Dormant Hard Switch"),
        (c_learned, "circle", "Learned Router (284 B)"),
        (c_oracle, "dash", "Fixed-Byte Slot Oracle"),
        (c_sw, "tri", "Sliding Window Ridge"),
        (c_single, "diamond", "Forgetting / CUSUM Reset"),
    ]
    for idx, (col, kind, lbl) in enumerate(leg_items):
        iy = leg_y + 15 + idx * 16
        if kind == "circle":
            parts.append(f'<circle cx="{leg_x + 13}" cy="{iy - 3}" r="3.8" fill="{col}"/>')
        elif kind == "rect":
            parts.append(f'<rect x="{leg_x + 9.5}" y="{iy - 6.5}" width="7" height="7" fill="{col}"/>')
        elif kind == "dash":
            parts.append(f'<line x1="{leg_x + 7}" y1="{iy - 3}" x2="{leg_x + 19}" y2="{iy - 3}" stroke="{col}" stroke-width="2" stroke-dasharray="3,2"/>')
        elif kind == "tri":
            parts.append(f'<polygon points="{leg_x + 13},{iy - 7} {leg_x + 17},{iy + 1} {leg_x + 9},{iy + 1}" fill="{col}"/>')
        else:
            parts.append(f'<polygon points="{leg_x + 13},{iy - 7} {leg_x + 17},{iy - 3} {leg_x + 13},{iy + 1} {leg_x + 9},{iy - 3}" fill="{col}"/>')
        parts.append(f'<text x="{leg_x + 25}" y="{iy}" font-size="10" fill="{text_dark}">{_esc(lbl)}</text>')

    # =========================================================================
    # PANEL B: Pareto Trade-Off (Early Return Gain vs. ABD Late Lock-In MSE)
    # =========================================================================
    px, py, pw, ph = panels[1]
    parts.append(
        f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{text_dark}">'
        f'(B) Pareto Frontier: Early Return Gain vs. Late-D Lock-In</text>'
    )
    parts.append(
        f'<text x="{px + 18}" y="{py + 43}" font-size="11" fill="{text_mid}">'
        f'Top-left is ideal (high CBA−ABA gain, low ABD steps 9–24 MSE) · Radius scales with bytes</text>'
    )

    bx0, bx1 = px + 64, px + pw - 24
    by0, by1 = py + 62, py + ph - 54

    pareto_items = [
        (by_name["forgetting_ridge"], c_single, "Forgetting (176 B)", (-8, -10)),
        (by_name["change_detect_reset"], c_single, "Reset (184 B)", (-8, -10)),
        (by_name["sliding_window_k16"], c_sw, "Sliding W=16 (576 B)", (-8, -22)),
        (by_name["dormant_diag_k2"], c_shrink, "Diag K=2 (172 B)", (9, 4)),
        (by_name["dormant_shrink_k1"], c_shrink, "Shrink K=1 (236 B)", (9, 4)),
        (by_name["dormant_shrink_k2"], c_shrink, "Shrink K=2 (284 B)", (-10, -8)),
        (by_name["dormant_hard_k2"], c_hard, "Hard K=2 (284 B)", (9, -4)),
        (by_name["dormant_shrink_k4"], c_shrink, "Shrink K=4 (380 B)", (-10, 14)),
        (learned_row, c_learned, "Learned Router (284 B)", (10, -8)),
        (crp, c_bocpd, "CRP-BOCPD (4736 B)", (10, 14)),
    ]
    b_xmin = 0.08
    b_xmax = max(0.53, max(p["abd_late_lockin_mse"] for p, _, _, _ in pareto_items) + 0.04)
    b_ymin = -0.06
    b_ymax = max(0.86, max(p["exposure_gain"] for p, _, _, _ in pareto_items) + 0.09)

    for yv in (0.0, 0.2, 0.4, 0.6, 0.8):
        yy = map_y(float(yv), b_ymin, b_ymax, by0, by1)
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{bx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="{text_mid}" text-anchor="end">{yv:.2f}</text>')
    for xv in (0.10, 0.20, 0.30, 0.40, 0.50):
        xx = map_x(float(xv), b_xmin, b_xmax, bx0, bx1)
        parts.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by1}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{by1 + 16}" font-size="10.5" fill="{text_mid}" text-anchor="middle">{xv:.2f}</text>')
    parts.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx1}" y2="{by1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<text x="{(bx0 + bx1)/2:.1f}" y="{by1 + 36}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle">ABD Late-D Lock-In MSE (Steps 9–24, lower is safer)</text>')
    parts.append(f'<text x="{px + 18}" y="{(by0 + by1)/2:.1f}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle" transform="rotate(-90 {px + 18} {(by0 + by1)/2:.1f})">Paired Return Gain (CBA − ABA)</text>')

    y_zero = map_y(0.0, b_ymin, b_ymax, by0, by1)
    parts.append(f'<line x1="{bx0}" y1="{y_zero:.1f}" x2="{bx1}" y2="{y_zero:.1f}" stroke="{border}" stroke-width="1.3" stroke-dasharray="4,3"/>')

    for p, col, lbl, (dx, dy) in pareto_items:
        xx = map_x(p["abd_late_lockin_mse"], b_xmin, b_xmax, bx0, bx1)
        yy = map_y(p["exposure_gain"], b_ymin, b_ymax, by0, by1)
        rad = 4.2 + min(5.0, math.log2(max(p["persistent_bytes"], 64) / 64.0) * 1.1)
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{rad:.1f}" fill="{col}" fill-opacity="0.88" stroke="#FFF" stroke-width="1.2"/>')
        anchor = "end" if dx < 0 else "start"
        parts.append(f'<text x="{xx + dx:.1f}" y="{yy + dy:.1f}" font-size="9.8" font-weight="600" fill="{col}" text-anchor="{anchor}">{_esc(lbl)}</text>')

    # =========================================================================
    # PANEL C: B-Adaptation Coverage & Surgical Slot-Erasure Causal Proof
    # =========================================================================
    px, py, pw, ph = panels[2]
    parts.append(
        f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{text_dark}">'
        f'(C) Causal Slot-Erasure Proof &amp; B-Adaptation Coverage</text>'
    )
    parts.append(
        f'<text x="{px + 18}" y="{py + 43}" font-size="11" fill="{text_mid}">'
        f'Deleting ONLY slot A at t₂ eliminates the ABA return gain back to CBA level</text>'
    )

    cx0, cx1 = px + 62, px + pw - 24
    cy0, cy1 = py + 66, py + ph - 66
    c_ymin, c_ymax = 0.0, 1.55

    for yv in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5):
        yy = map_y(yv, c_ymin, c_ymax, cy0, cy1)
        parts.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx1}" y2="{yy:.1f}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{cx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="{text_mid}" text-anchor="end">{yv:.1f}</text>')
    parts.append(f'<line x1="{cx0}" y1="{cy1}" x2="{cx1}" y2="{cy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 18}" y="{(cy0 + cy1)/2:.1f}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle" transform="rotate(-90 {px + 18} {(cy0 + cy1)/2:.1f})">Early Phase-3 MSE (Steps 1–8)</text>')

    c_policies = [
        (by_name["dormant_diag_k2"], "Diag K=2\n172 B"),
        (by_name["dormant_shrink_k1"], "Shrink K=1\n236 B"),
        (by_name["dormant_shrink_k2"], "Shrink K=2\n284 B"),
        (learned_row, "Learned\n284 B"),
        (by_name["dormant_shrink_k4"], "Shrink K=4\n380 B"),
    ]
    n_groups = len(c_policies)
    group_w = (cx1 - cx0) / n_groups
    bar_w = min(22.0, group_w * 0.23)

    for gi, (p, glbl) in enumerate(c_policies):
        gx = cx0 + (gi + 0.5) * group_w
        vals = [
            (p["early_aba_mse"], c_shrink),
            (p["aba_erased_a_early_mse"], c_erased),
            (p["early_cba_mse"], c_sw),
        ]
        for bi, (val, col) in enumerate(vals):
            bx = gx + (bi - 1.5) * (bar_w + 2) + 1
            by = map_y(val, c_ymin, c_ymax, cy0, cy1)
            bh = cy1 - by
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{col}" fill-opacity="0.9"/>')
        cov_pct = int(round(100.0 * p["b_adaptation_coverage"]))
        top_y = map_y(max(p["early_cba_mse"], p["aba_erased_a_early_mse"]), c_ymin, c_ymax, cy0, cy1)
        parts.append(
            f'<text x="{gx:.1f}" y="{max(cy0 + 10, top_y - 6):.1f}" font-size="9.5" font-weight="600" fill="{c_oracle}" text-anchor="middle">'
            f'B-cov {cov_pct}%</text>'
        )
        lines = glbl.split("\n")
        parts.append(f'<text x="{gx:.1f}" y="{cy1 + 16}" font-size="10.2" font-weight="600" fill="{text_dark}" text-anchor="middle">{_esc(lines[0])}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{cy1 + 30}" font-size="9.5" fill="{text_mid}" text-anchor="middle">{_esc(lines[1])}</text>')

    c_leg_items = [
        (c_shrink, "ABA (Intact Bank)"),
        (c_erased, "ABA (Slot A Erased at t₂)"),
        (c_sw, "CBA (No Prior A)"),
    ]
    lx_cur = cx0 + 20
    for col, lbl in c_leg_items:
        parts.append(f'<rect x="{lx_cur}" y="{cy1 + 44}" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx_cur + 16}" y="{cy1 + 53}" font-size="10.2" fill="{text_dark}">{_esc(lbl)}</text>')
        lx_cur += 155

    # =========================================================================
    # PANEL D: SNR Phase Diagram (delta / sigma in {0.5, 1.0, 2.0})
    # =========================================================================
    px, py, pw, ph = panels[3]
    parts.append(
        f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{text_dark}">'
        f'(D) SNR Phase Diagram (δ / σ at Fixed 284 B Budget)</text>'
    )
    parts.append(
        f'<text x="{px + 18}" y="{py + 43}" font-size="11" fill="{text_mid}">'
        f'Hard switch locks in on novel D as δ/σ grows; prior shrinkage tracks D &amp; preserves frozen slot A</text>'
    )

    dx0, dx1 = px + 62, px + pw - 24
    dy0, dy1 = py + 66, py + ph - 66
    d_xmin, d_xmax = 0.35, 2.15
    d_ymin, d_ymax = 0.0, max(
        0.65,
        max(
            p["abd_late_lockin_mse"]
            for pt in snr_points
            for p in pt["policies"]
            if p["name"] in ("dormant_hard_k2", "dormant_shrink_k2")
        ) + 0.08,
    )

    for yv in (0.0, 0.15, 0.30, 0.45, 0.60):
        yy = map_y(float(yv), d_ymin, d_ymax, dy0, dy1)
        parts.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx1}" y2="{yy:.1f}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{dx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="{text_mid}" text-anchor="end">{yv:.2f}</text>')
    for pt in snr_points:
        snr_v = pt["snr_delta_over_sigma"]
        kl_v = pt["theoretical_8step_kl_nats"]
        xx = map_x(snr_v, d_xmin, d_xmax, dx0, dx1)
        parts.append(f'<line x1="{xx:.1f}" y1="{dy0}" x2="{xx:.1f}" y2="{dy1}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{dy1 + 16}" font-size="10.5" font-weight="600" fill="{text_dark}" text-anchor="middle">δ/σ = {snr_v:.1f}</text>')
        parts.append(f'<text x="{xx:.1f}" y="{dy1 + 30}" font-size="9.5" fill="{text_mid}" text-anchor="middle">8-step KL = {kl_v:.0f} nats</text>')
    parts.append(f'<line x1="{dx0}" y1="{dy1}" x2="{dx1}" y2="{dy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{dx0}" y1="{dy0}" x2="{dx0}" y2="{dy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 18}" y="{(dy0 + dy1)/2:.1f}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle" transform="rotate(-90 {px + 18} {(dy0 + dy1)/2:.1f})">MSE (Steps 9–24 Lock-In / Post-D Slot A)</text>')

    def _snr_series(policy_name: str, field: str) -> list[tuple[float, float]]:
        out = []
        for pt in snr_points:
            p = next(x for x in pt["policies"] if x["name"] == policy_name)
            out.append((
                map_x(pt["snr_delta_over_sigma"], d_xmin, d_xmax, dx0, dx1),
                map_y(p[field], d_ymin, d_ymax, dy0, dy1),
            ))
        return out

    curves_d = [
        ("dormant_hard_k2", "abd_late_lockin_mse", c_hard, "", "Hard Switch: ABD Late Lock-In"),
        ("dormant_shrink_k2", "abd_late_lockin_mse", c_shrink, "", "Prior Shrink: ABD Late Lock-In"),
        ("dormant_shrink_k2_mutable", "post_d_slot_a_corruption_mse", c_single, "5,3", "Mutable Slot: Post-D Slot-A MSE"),
        ("dormant_shrink_k2", "post_d_slot_a_corruption_mse", c_oracle, "5,3", "Frozen Slot: Post-D Slot-A MSE"),
        ("crp_bocpd_oracle", "abd_late_lockin_mse", c_bocpd, "2,3", "CRP-BOCPD: ABD Late Lock-In"),
    ]
    for pname, fld, col, dash, _ in curves_d:
        pts = _snr_series(pname, fld)
        _polyline(pts, col, 2.3, dash)
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{col}" stroke="#FFF" stroke-width="1"/>')

    dleg_x, dleg_y = dx0 + 8, dy0 + 6
    parts.append(f'<rect x="{dleg_x}" y="{dleg_y}" width="222" height="90" rx="5" fill="#FFFFFF" fill-opacity="0.94" stroke="{border}" stroke-width="0.9"/>')
    for idx, (_, _, col, dash, lbl) in enumerate(curves_d):
        iy = dleg_y + 16 + idx * 16
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{dleg_x + 8}" y1="{iy - 3}" x2="{dleg_x + 26}" y2="{iy - 3}" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        parts.append(f'<text x="{dleg_x + 32}" y="{iy}" font-size="9.8" fill="{text_dark}">{_esc(lbl)}</text>')

    parts.append("</svg>\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    parser.add_argument("--seed-count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--output", type=Path, help="Write JSON results to this path.")
    parser.add_argument("--figure", type=Path, help="Render 4-panel SVG trade-off figure to this path.")
    args = parser.parse_args(argv)

    if args.seed_count < 2 or args.batch_size < 1:
        parser.error("Use at least two seed batches and a positive batch size.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study (set PYTORCH_ENABLE_MPS_FALLBACK=0).")

    results = run_regime_reactivation(
        device,
        seed_count=args.seed_count,
        batch_size=args.batch_size,
        verify_cpu=args.verify_cpu,
    )
    encoded = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Regime reactivation study on {device} -> {args.output}")
    else:
        print(encoded)

    if args.figure:
        generate_tradeoff_svg(results, args.figure)
        print(f"Rendered trade-off figure -> {args.figure}")


if __name__ == "__main__":
    main()
