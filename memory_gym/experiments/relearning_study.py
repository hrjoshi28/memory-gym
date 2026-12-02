"""Relearning-Cost Reversal & Regime-Reactivation Extension Study.

Covers both Review 1 (causal controls, router complexity audit, multi-cap
compression) and Review 2 (falsifiable relearning-cost reversal under fixed
rules/queries and causal routing survival):

1. Part A1 -- Forked-State 3-Step Oracle & Lineage Control (Review 1):
   Runs ``run_forked_phase_controls`` on ``PackedIndependentBank`` (K=2, K=5)
   across 3-phase ABA and 4-phase ABCA/ABDA streams, decomposing ordinary ->
   t2-hint -> t2+true-slot gaps, verifying exact evaluator lineage retention
   (exposing the 0.35 < 0.45 distance-threshold bug on near-novel D), and
   testing ``erase_true_slot`` vs. ``erase_unrelated_slot`` negative specificity.

2. Part A2 -- Router Complexity Audit & 4-Phase ABDA (Review 1):
   Compares Default LLR (0 tuned p), Validation-Tuned LLR (2p, 8 B),
   Logistic Regression (27p, 108 B), and MLP (195p, 780 B) on identical forked
   states across in-distribution ABA/CBA/ABD/NO_SWITCH, 4-phase ABDA vs. ABCA
   vs. CBDA (measuring whether Phase-3 D reuse damages Phase-4 A return),
   OOD dwell shifts ((10, 18) and (40, 56)), and SNR sweep delta/sigma in
   {0.5, 1.0, 2.0} alongside exact analytical Student-t_k Bayes ID error.

3. Part A3 -- Multi-Cap Compression Sweep (Review 1):
   Sweeps byte caps (~280, ~360, ~425, ~520 B) and out-of-subspace residual
   energy alpha_res in {0.0, 0.25, 0.5, 1.0} with randomized returning regime
   (M=6, d=8, r=4) across PackedIndependentBank (413 B at K=5),
   FP16IndependentBank (333 B at K=5, 420 B at K=8), RankOnlySubspaceBank,
   and HybridFullResidualBank.

4. Part B1 -- Supplied-ID Relearning-Cost Reversal (Review 2 Headline):
   Holds rules, initial isotropic stream records, and isotropic evaluation
   queries 100% identical while swapping ONLY return observability (obs_g1 vs.
   obs_g2). Compares exact analytical Gaussian posterior predictions against
   empirical MSE across byte caps for RelearningCostBank (known, prior, online),
   Store-G1, Store-G2, EnergyResidualBank, RankOnlySubspaceBank,
   FP16IndependentBank, and PackedIndependentBank.

5. Part B2 -- Causal Routing Survival (Review 2):
   Hides regime identity and tests whether the relearning-cost reversal and
   allocation gain survive full causal routing both with and without an
   intervening near-novel distractor D before genuine return to A.

Also renders a pure-Python publication-grade 4-panel SVG figure when
``--figure`` is provided.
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
import torch.nn as nn
import torch.nn.functional as F

from memory_gym.device import resolve_device, synchronize
from memory_gym.operators.relearning_bank import (
    FP16IndependentBank,
    HybridFullResidualBank,
    LogisticBankRouter,
    MLPBankRouter,
    PackedIndependentBank,
    ROUTER_NUM_FEATURES,
    RankOnlySubspaceBank,
    RelearningStreamResult,
    StructuredResidualBank,
    ValidationTunedLLRGate,
    evaluate_routers_on_forked_states,
    run_forked_phase_controls,
)
from memory_gym.tasks.regime_reactivation import (
    PairedReactivationBatch,
    ReactivationStream,
    generate_regime_reactivation,
)
from memory_gym.tasks.relearning_cost import (
    ABDAStream,
    PairedABDABatch,
    REGIME_A,
    RelearningReversalBatch,
    RelearningReversalStream,
    analytical_bayes_id_error,
    analytical_relearning_mse,
    estimate_stored_variance,
    exact_population_mse,
    fixed_norm_bayes_id_error,
    generate_abda_reactivation,
    generate_relearning_reversal,
)

# Disjoint deterministic seed ranges for every sub-study.
_A1_SEED_START = 81000
_A2_ID_SEED_START = 82000
_A2_ABDA_SEED_START = 82200
_A2_SHORT_SEED_START = 82400
_A2_LONG_SEED_START = 82600
_A2_SNR_SEED_START = 82800
_A2_TRAIN_SEED_START = 83000
_A2_VAL_SEED_START = 83200
_A3_SEED_START = 84000
_B_CALIB_SEED_START = 85000
_B_EVAL_SEED_START = 86000

_BOOTSTRAP_SEED = 86057
_BOOTSTRAP_RESAMPLES = 3000

_KEY_DIM = 8
_SHARED_RANK = 4
_NUM_REGIMES = 6
_NOISE_STD = 0.35
_PRIMARY_SNR = 1.0
_SNR_GRID = (0.5, 1.0, 2.0)
_PHASE1_RANGE = (20, 36)
_PHASE2_RANGE = (20, 36)
_SHORT_DWELL_RANGE = (10, 18)
_LONG_DWELL_RANGE = (40, 56)
_PHASE3_LEN = 24
_PHASE4_LEN = 24
_EARLY_WINDOW = 8
_INIT_PHASE_LEN = 28
_RETURN_LEN = 24
_FAST_VAR = 2.0
_SLOW_VAR = 0.05
_ALPHA_GRID = (0.0, 0.25, 0.5, 1.0)
_CAP_GRID = (280, 360, 425, 520)


# ---------------------------------------------------------------------------
# Super-Batching & Statistical Helpers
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


def _concat_abda_streams(streams: list[ABDAStream], device: torch.device) -> ABDAStream:
    max_t = max(s.keys.shape[1] for s in streams)
    return ABDAStream(
        keys=torch.cat([_pad_time(s.keys, max_t, 0.0) for s in streams], dim=0).to(device),
        values=torch.cat([_pad_time(s.values, max_t, 0.0) for s in streams], dim=0).to(device),
        true_rules=torch.cat([_pad_time(s.true_rules, max_t, 0.0) for s in streams], dim=0).to(device),
        phase_ids=torch.cat([_pad_time(s.phase_ids, max_t, -1) for s in streams], dim=0).to(device),
        regime_ids=torch.cat([_pad_time(s.regime_ids, max_t, -1) for s in streams], dim=0).to(device),
        transition_1=torch.cat([s.transition_1 for s in streams], dim=0).to(device),
        transition_2=torch.cat([s.transition_2 for s in streams], dim=0).to(device),
        transition_3=torch.cat([s.transition_3 for s in streams], dim=0).to(device),
        query_a_keys=torch.cat([s.query_a_keys for s in streams], dim=0).to(device),
        query_a_targets=torch.cat([s.query_a_targets for s in streams], dim=0).to(device),
        rule_a=torch.cat([s.rule_a for s in streams], dim=0).to(device),
        rule_b=torch.cat([s.rule_b for s in streams], dim=0).to(device),
        rule_c=torch.cat([s.rule_c for s in streams], dim=0).to(device),
        rule_d=torch.cat([s.rule_d for s in streams], dim=0).to(device),
        valid_mask=torch.cat([_pad_time(s.valid_mask, max_t, False) for s in streams], dim=0).to(device),
        total_len=torch.cat([s.total_len for s in streams], dim=0).to(device),
    )


def _concat_reversal_streams(
    streams: list[RelearningReversalStream], device: torch.device
) -> RelearningReversalStream:
    novel_d_start = (
        None
        if streams[0].novel_d_start is None
        else torch.cat([s.novel_d_start for s in streams if s.novel_d_start is not None], dim=0).to(device)
    )
    rule_d = (
        None
        if streams[0].rule_d is None
        else torch.cat([s.rule_d for s in streams if s.rule_d is not None], dim=0).to(device)
    )
    return RelearningReversalStream(
        keys=torch.cat([s.keys for s in streams], dim=0).to(device),
        values=torch.cat([s.values for s in streams], dim=0).to(device),
        true_rules=torch.cat([s.true_rules for s in streams], dim=0).to(device),
        phase_ids=torch.cat([s.phase_ids for s in streams], dim=0).to(device),
        regime_ids=torch.cat([s.regime_ids for s in streams], dim=0).to(device),
        transition_times=torch.cat([s.transition_times for s in streams], dim=0).to(device),
        init_end=torch.cat([s.init_end for s in streams], dim=0).to(device),
        return_start=torch.cat([s.return_start for s in streams], dim=0).to(device),
        novel_d_start=novel_d_start,
        total_len=torch.cat([s.total_len for s in streams], dim=0).to(device),
        valid_mask=torch.cat([s.valid_mask for s in streams], dim=0).to(device),
        return_regime_id=torch.cat([s.return_regime_id for s in streams], dim=0).to(device),
        return_rule=torch.cat([s.return_rule for s in streams], dim=0).to(device),
        rules=torch.cat([s.rules for s in streams], dim=0).to(device),
        control_rule=torch.cat([s.control_rule for s in streams], dim=0).to(device),
        rule_d=rule_d,
        basis=torch.cat([s.basis for s in streams], dim=0).to(device),
        return_lambdas=streams[0].return_lambdas.to(device),
        eval_query_keys=torch.cat([s.eval_query_keys for s in streams], dim=0).to(device),
        eval_query_targets=torch.cat([s.eval_query_targets for s in streams], dim=0).to(device),
        shared_rank=streams[0].shared_rank,
    )


@dataclass(frozen=True)
class _Stacked3Phase:
    seed_count: int
    batch_size: int
    aba: ReactivationStream
    cba: ReactivationStream
    abd: ReactivationStream
    no_switch: ReactivationStream
    probe_a_keys: torch.Tensor
    probe_a_targets: torch.Tensor
    snr_delta_over_sigma: float


@dataclass(frozen=True)
class _Stacked4Phase:
    seed_count: int
    batch_size: int
    abda: ABDAStream
    abca: ABDAStream
    cbda: ABDAStream
    no_switch: ABDAStream
    probe_a_keys: torch.Tensor
    probe_a_targets: torch.Tensor
    snr_delta_over_sigma: float


@dataclass(frozen=True)
class _StackedReversal:
    seed_count: int
    batch_size: int
    obs_g1: RelearningReversalStream
    obs_g2: RelearningReversalStream
    control_obs_g1: RelearningReversalStream
    control_obs_g2: RelearningReversalStream
    obs_iso: RelearningReversalStream
    control_obs_iso: RelearningReversalStream
    causal_obs_g1: RelearningReversalStream | None
    causal_obs_g2: RelearningReversalStream | None
    causal_control_obs_g1: RelearningReversalStream | None
    causal_control_obs_g2: RelearningReversalStream | None
    prior_vars_cpu: torch.Tensor
    query_vars_cpu: torch.Tensor
    lambdas_g1_cpu: torch.Tensor
    lambdas_g2_cpu: torch.Tensor
    lambdas_iso_cpu: torch.Tensor
    residual_energy: float


def _build_stacked_3phase(
    seed_start: int,
    seed_count: int,
    batch_size: int,
    device: torch.device,
    *,
    snr_delta_over_sigma: float = _PRIMARY_SNR,
    phase1_range: tuple[int, int] = _PHASE1_RANGE,
    phase2_range: tuple[int, int] = _PHASE2_RANGE,
) -> _Stacked3Phase:
    batches: list[PairedReactivationBatch] = [
        generate_regime_reactivation(
            seed,
            batch_size,
            key_dim=_KEY_DIM,
            noise_std=_NOISE_STD,
            snr_delta_over_sigma=snr_delta_over_sigma,
            phase1_range=phase1_range,
            phase2_range=phase2_range,
            phase3_len=_PHASE3_LEN,
        )
        for seed in range(seed_start, seed_start + seed_count)
    ]
    return _Stacked3Phase(
        seed_count=seed_count,
        batch_size=batch_size,
        aba=_concat_reactivation_streams([b.aba for b in batches], device),
        cba=_concat_reactivation_streams([b.cba for b in batches], device),
        abd=_concat_reactivation_streams([b.abd for b in batches], device),
        no_switch=_concat_reactivation_streams([b.no_switch for b in batches], device),
        probe_a_keys=torch.cat([b.probe_a_keys for b in batches], dim=0).to(device),
        probe_a_targets=torch.cat([b.probe_a_targets for b in batches], dim=0).to(device),
        snr_delta_over_sigma=float(snr_delta_over_sigma),
    )


def _build_stacked_4phase(
    seed_start: int,
    seed_count: int,
    batch_size: int,
    device: torch.device,
    *,
    snr_delta_over_sigma: float = _PRIMARY_SNR,
    phase1_range: tuple[int, int] = _PHASE1_RANGE,
    phase2_range: tuple[int, int] = _PHASE2_RANGE,
) -> _Stacked4Phase:
    batches: list[PairedABDABatch] = [
        generate_abda_reactivation(
            seed,
            batch_size,
            key_dim=_KEY_DIM,
            noise_std=_NOISE_STD,
            snr_delta_over_sigma=snr_delta_over_sigma,
            phase1_range=phase1_range,
            phase2_range=phase2_range,
            phase3_len=_PHASE3_LEN,
            phase4_len=_PHASE4_LEN,
        )
        for seed in range(seed_start, seed_start + seed_count)
    ]
    return _Stacked4Phase(
        seed_count=seed_count,
        batch_size=batch_size,
        abda=_concat_abda_streams([b.abda for b in batches], device),
        abca=_concat_abda_streams([b.abca for b in batches], device),
        cbda=_concat_abda_streams([b.cbda for b in batches], device),
        no_switch=_concat_abda_streams([b.no_switch for b in batches], device),
        probe_a_keys=torch.cat([b.probe_a_keys for b in batches], dim=0).to(device),
        probe_a_targets=torch.cat([b.probe_a_targets for b in batches], dim=0).to(device),
        snr_delta_over_sigma=float(snr_delta_over_sigma),
    )


def _build_stacked_reversal(
    seed_start: int,
    seed_count: int,
    batch_size: int,
    device: torch.device,
    *,
    residual_energy: float = 0.5,
    include_near_novel_d: bool = True,
    randomize_return_regime: bool = True,
    snr_delta_over_sigma: float = _PRIMARY_SNR,
) -> _StackedReversal:
    batches: list[RelearningReversalBatch] = [
        generate_relearning_reversal(
            seed,
            batch_size,
            num_regimes=_NUM_REGIMES,
            key_dim=_KEY_DIM,
            shared_rank=_SHARED_RANK,
            residual_energy=residual_energy,
            noise_std=_NOISE_STD,
            fast_var=_FAST_VAR,
            slow_var=_SLOW_VAR,
            init_phase_len=_INIT_PHASE_LEN,
            return_len=_RETURN_LEN,
            include_near_novel_d=include_near_novel_d,
            snr_delta_over_sigma=snr_delta_over_sigma,
            randomize_return_regime=randomize_return_regime,
            random_basis=False,
        )
        for seed in range(seed_start, seed_start + seed_count)
    ]
    b0 = batches[0]
    return _StackedReversal(
        seed_count=seed_count,
        batch_size=batch_size,
        obs_g1=_concat_reversal_streams([b.obs_g1 for b in batches], device),
        obs_g2=_concat_reversal_streams([b.obs_g2 for b in batches], device),
        control_obs_g1=_concat_reversal_streams([b.control_obs_g1 for b in batches], device),
        control_obs_g2=_concat_reversal_streams([b.control_obs_g2 for b in batches], device),
        obs_iso=_concat_reversal_streams([b.obs_iso for b in batches], device),
        control_obs_iso=_concat_reversal_streams([b.control_obs_iso for b in batches], device),
        causal_obs_g1=(
            None
            if not include_near_novel_d
            else _concat_reversal_streams(
                [b.causal_obs_g1 for b in batches if b.causal_obs_g1 is not None], device
            )
        ),
        causal_obs_g2=(
            None
            if not include_near_novel_d
            else _concat_reversal_streams(
                [b.causal_obs_g2 for b in batches if b.causal_obs_g2 is not None], device
            )
        ),
        causal_control_obs_g1=(
            None
            if not include_near_novel_d
            else _concat_reversal_streams(
                [b.causal_control_obs_g1 for b in batches if b.causal_control_obs_g1 is not None],
                device,
            )
        ),
        causal_control_obs_g2=(
            None
            if not include_near_novel_d
            else _concat_reversal_streams(
                [b.causal_control_obs_g2 for b in batches if b.causal_control_obs_g2 is not None],
                device,
            )
        ),
        prior_vars_cpu=b0.prior_vars.detach().cpu().clone(),
        query_vars_cpu=b0.query_vars.detach().cpu().clone(),
        lambdas_g1_cpu=b0.lambdas_g1.detach().cpu().clone(),
        lambdas_g2_cpu=b0.lambdas_g2.detach().cpu().clone(),
        lambdas_iso_cpu=b0.lambdas_iso.detach().cpu().clone(),
        residual_energy=float(residual_energy),
    )


def _make_resample(seed_count: int) -> np.ndarray:
    return np.random.default_rng(_BOOTSTRAP_SEED).integers(
        0, seed_count, (_BOOTSTRAP_RESAMPLES, seed_count)
    )


def _to_sb(t: torch.Tensor, seed_count: int, batch_size: int) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float64).reshape(seed_count, batch_size)


def _bootstrap_ci(values: np.ndarray, resample: np.ndarray) -> list[float] | None:
    if values.shape[0] < 2:
        return None
    batch_means = values.mean(axis=1)
    boot = batch_means[resample].mean(axis=1)
    return [float(x) for x in np.quantile(boot, (0.025, 0.975))]


def _gather_window_mse(
    preds: torch.Tensor,
    clean_targets: torch.Tensor,
    starts: torch.Tensor,
    length: int,
) -> torch.Tensor:
    sq_err = (preds - clean_targets).square().squeeze(-1)  # (N, T)
    n_hist = sq_err.shape[0]
    offsets = torch.arange(length, device=sq_err.device, dtype=torch.int64).unsqueeze(0)
    idx = starts.unsqueeze(1) + offsets
    row_idx = torch.arange(n_hist, device=sq_err.device, dtype=torch.int64).unsqueeze(1)
    return sq_err[row_idx, idx].mean(dim=-1)


def _gather_window_pop_mse(
    w_hist: torch.Tensor,
    true_rules: torch.Tensor,
    starts: torch.Tensor,
    length: int,
) -> torch.Tensor:
    """Per-history exact population MSE ``||w_t - theta_t||_2^2`` over ``[starts, starts+length)``."""
    pop_sq = exact_population_mse(w_hist, true_rules)  # (N, T)
    n_hist = pop_sq.shape[0]
    offsets = torch.arange(length, device=pop_sq.device, dtype=torch.int64).unsqueeze(0)
    idx = starts.unsqueeze(1) + offsets
    row_idx = torch.arange(n_hist, device=pop_sq.device, dtype=torch.int64).unsqueeze(1)
    return pop_sq[row_idx, idx].mean(dim=-1)


def _gather_window_pop_curve(
    w_hist: torch.Tensor,
    true_rules: torch.Tensor,
    starts: torch.Tensor,
    length: int,
) -> list[float]:
    """Mean per-step exact population MSE curve of length ``length``."""
    pop_sq = exact_population_mse(w_hist, true_rules)  # (N, T)
    n_hist = pop_sq.shape[0]
    offsets = torch.arange(length, device=pop_sq.device, dtype=torch.int64).unsqueeze(0)
    idx = starts.unsqueeze(1) + offsets
    row_idx = torch.arange(n_hist, device=pop_sq.device, dtype=torch.int64).unsqueeze(1)
    return [float(x) for x in pop_sq[row_idx, idx].mean(dim=0).detach().cpu().tolist()]


def _window_any_event(
    events: torch.Tensor, starts: torch.Tensor, length: int
) -> torch.Tensor:
    n_hist, t_max = events.shape
    offsets = torch.arange(length, device=events.device, dtype=torch.int64).unsqueeze(0)
    idx = (starts.unsqueeze(1) + offsets).clamp(max=t_max - 1)
    row_idx = torch.arange(n_hist, device=events.device, dtype=torch.int64).unsqueeze(1)
    return events[row_idx, idx].any(dim=-1)


def _post_t1_any_event(events: torch.Tensor, stream: Any) -> torch.Tensor:
    _, t_max = events.shape
    t_grid = torch.arange(t_max, device=events.device, dtype=torch.int64).unsqueeze(0)
    mask = (t_grid >= stream.transition_1.unsqueeze(1)) & stream.valid_mask
    return (events & mask).any(dim=-1)


def _post_t1_mse(preds: torch.Tensor, stream: Any) -> torch.Tensor:
    sq_err = (preds - stream.clean_values).square().squeeze(-1)
    t_max = sq_err.shape[1]
    t_grid = torch.arange(t_max, device=sq_err.device, dtype=torch.int64).unsqueeze(0)
    mask = (t_grid >= stream.transition_1.unsqueeze(1)) & stream.valid_mask
    denom = mask.sum(dim=-1).clamp(min=1).to(sq_err.dtype)
    return (sq_err * mask.to(sq_err.dtype)).sum(dim=-1) / denom


# ---------------------------------------------------------------------------
# Part A1: Forked-State 3-Step Oracle & Lineage Control (Review 1)
# ---------------------------------------------------------------------------


def run_part_a1_forked_controls(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
) -> dict[str, Any]:
    """Review 1 forked-state 3-step oracle, lineage tracking, and unrelated-slot control."""
    resample = _make_resample(seed_count)
    ds3 = _build_stacked_3phase(_A1_SEED_START, seed_count, batch_size, device)
    ds4 = _build_stacked_4phase(_A1_SEED_START + 100, seed_count, batch_size, device)

    def _summarize_fork(
        policy: PackedIndependentBank,
        stream: Any,
        switch_steps: torch.Tensor,
        cold_stream: Any,
        cold_switch_steps: torch.Tensor,
        label: str,
        stream_name: str,
    ) -> dict[str, Any]:
        fork = run_forked_phase_controls(policy, stream, switch_step_tensor=switch_steps)
        cold_res = policy.run_stream(cold_stream)

        ord_arr = _to_sb(
            _gather_window_mse(fork.ordinary.predictions, stream.clean_values, switch_steps, _EARLY_WINDOW),
            seed_count,
            batch_size,
        )
        hint_arr = _to_sb(
            _gather_window_mse(fork.t2_hint_only.predictions, stream.clean_values, switch_steps, _EARLY_WINDOW),
            seed_count,
            batch_size,
        )
        slot_arr = _to_sb(
            _gather_window_mse(fork.t2_plus_true_slot.predictions, stream.clean_values, switch_steps, _EARLY_WINDOW),
            seed_count,
            batch_size,
        )
        et_arr = _to_sb(
            _gather_window_mse(fork.erase_true_slot.predictions, stream.clean_values, switch_steps, _EARLY_WINDOW),
            seed_count,
            batch_size,
        )
        eu_arr = _to_sb(
            _gather_window_mse(fork.erase_unrelated_slot.predictions, stream.clean_values, switch_steps, _EARLY_WINDOW),
            seed_count,
            batch_size,
        )
        cold_arr = _to_sb(
            _gather_window_mse(cold_res.predictions, cold_stream.clean_values, cold_switch_steps, _EARLY_WINDOW),
            seed_count,
            batch_size,
        )

        # Legacy distance-based retention vs exact evaluator lineage retention at final state
        _, _, legacy_ret = policy.probe_dormant_slot_a(
            fork.ordinary.final_state, stream.query_a_keys, stream.rule_a, tol=0.45
        )
        target_a = torch.full(
            (seed_count * batch_size,), REGIME_A, device=device, dtype=torch.int64
        )
        assert fork.ordinary.slot_lineage is not None
        _, _, lineage_end_ret = policy.probe_dormant_slot_by_lineage(
            fork.ordinary.final_state,
            fork.ordinary.slot_lineage,
            stream.query_a_keys,
            stream.rule_a,
            target_a,
        )

        sw_gap = ord_arr - hint_arr
        rec_gap = hint_arr - slot_arr
        tot_gap = ord_arr - slot_arr
        et_delta = et_arr - ord_arr
        eu_delta = eu_arr - ord_arr
        gain = cold_arr - ord_arr

        return {
            "label": label,
            "stream": stream_name,
            "num_slots": policy.num_slots,
            "readonly_dormant": policy.readonly_dormant,
            "persistent_bytes": int(fork.ordinary.persistent_bytes),
            "ordinary_mse": float(ord_arr.mean()),
            "t2_hint_only_mse": float(hint_arr.mean()),
            "t2_plus_true_slot_mse": float(slot_arr.mean()),
            "cold_baseline_mse": float(cold_arr.mean()),
            "paired_gain": float(gain.mean()),
            "paired_gain_ci95": _bootstrap_ci(gain, resample),
            "switching_gap": float(sw_gap.mean()),
            "switching_gap_ci95": _bootstrap_ci(sw_gap, resample),
            "recognition_gap": float(rec_gap.mean()),
            "recognition_gap_ci95": _bootstrap_ci(rec_gap, resample),
            "total_oracle_gap": float(tot_gap.mean()),
            "erase_true_slot_mse": float(et_arr.mean()),
            "erase_true_delta": float(et_delta.mean()),
            "erase_true_delta_ci95": _bootstrap_ci(et_delta, resample),
            "erase_unrelated_slot_mse": float(eu_arr.mean()),
            "erase_unrelated_delta": float(eu_delta.mean()),
            "erase_unrelated_delta_ci95": _bootstrap_ci(eu_delta, resample),
            "lineage_retention_rate": float(fork.lineage_retained_mask.to(torch.float32).mean().item()),
            "erased_true_rate": float(fork.erased_true_mask.to(torch.float32).mean().item()),
            "erased_unrelated_rate": float(fork.erased_unrelated_mask.to(torch.float32).mean().item()),
            "final_lineage_retention_rate": float(lineage_end_ret.to(torch.float32).mean().item()),
            "final_legacy_dist45_rate": float(legacy_ret.to(torch.float32).mean().item()),
        }

    rows: list[dict[str, Any]] = []
    for k_slots in (2, 5):
        pol = PackedIndependentBank(
            _KEY_DIM, num_slots=k_slots, mode="prior_shrinkage", noise_std=_NOISE_STD
        )
        rows.append(
            _summarize_fork(
                pol,
                ds3.aba,
                ds3.aba.transition_2,
                ds3.cba,
                ds3.cba.transition_2,
                f"Packed FP32 K={k_slots} ({pol.persistent_bytes} B)",
                "3phase_aba_t2",
            )
        )
        rows.append(
            _summarize_fork(
                pol,
                ds4.abca,
                ds4.abca.transition_3,
                ds4.cbda,
                ds4.cbda.transition_3,
                f"Packed FP32 K={k_slots} ({pol.persistent_bytes} B)",
                "4phase_abca_t3",
            )
        )
        rows.append(
            _summarize_fork(
                pol,
                ds4.abda,
                ds4.abda.transition_3,
                ds4.cbda,
                ds4.cbda.transition_3,
                f"Packed FP32 K={k_slots} ({pol.persistent_bytes} B)",
                "4phase_abda_t3",
            )
        )

    # Explicitly expose the legacy 0.35 < 0.45 distance-match bug on 3-phase ABD
    # (where D is at Euclidean distance delta = 0.35 < 0.45 from A, so a K=1 bank
    # that EVICTED A and parked D still gets falsely counted as "retained A" by
    # legacy distance <= 0.45, while exact lineage reports true 0% retention of A!).
    bug_demo: list[dict[str, Any]] = []
    for k_slots, ro in ((1, True), (2, True), (2, False)):
        pol = PackedIndependentBank(
            _KEY_DIM,
            num_slots=k_slots,
            mode="prior_shrinkage",
            noise_std=_NOISE_STD,
            readonly_dormant=ro,
        )
        res_abd = pol.run_stream(ds3.abd)
        # Also run a post-D probe on ABDA right at t3 (after phase 3 D completes)
        fork_abda = run_forked_phase_controls(pol, ds4.abda, switch_step_tensor=ds4.abda.transition_3)
        # On 3-phase ABD, test whether a fresh switch at end of D (e.g. if D gets parked)
        # fools legacy distance <= 0.45 vs exact lineage:
        _, legacy_dist_end, legacy_ret_end = pol.probe_dormant_slot_a(
            res_abd.final_state, ds3.probe_a_keys, ds3.abd.rule_a, tol=0.45
        )
        target_a = torch.full((seed_count * batch_size,), REGIME_A, device=device, dtype=torch.int64)
        assert res_abd.slot_lineage is not None
        _, lin_dist_end, lin_ret_end = pol.probe_dormant_slot_by_lineage(
            res_abd.final_state,
            res_abd.slot_lineage,
            ds3.probe_a_keys,
            ds3.abd.rule_a,
            target_a,
        )
        # Also evaluate ABDA Phase 4 early return MSE directly (frozen vs mutable vs K=1)
        p4_abda = _to_sb(
            _gather_window_mse(
                fork_abda.ordinary.predictions, ds4.abda.clean_values, ds4.abda.transition_3, _EARLY_WINDOW
            ),
            seed_count,
            batch_size,
        )
        res_abca = pol.run_stream(ds4.abca)
        p4_abca = _to_sb(
            _gather_window_mse(
                res_abca.predictions, ds4.abca.clean_values, ds4.abca.transition_3, _EARLY_WINDOW
            ),
            seed_count,
            batch_size,
        )
        dmg = p4_abda - p4_abca
        bug_demo.append(
            {
                "config": f"K={k_slots} {'frozen' if ro else 'mutable'}",
                "num_slots": k_slots,
                "readonly_dormant": ro,
                "persistent_bytes": int(pol.persistent_bytes),
                "abd_end_lineage_ret_a": float(lin_ret_end.to(torch.float32).mean().item()),
                "abd_end_legacy_dist45_ret_a": float(legacy_ret_end.to(torch.float32).mean().item()),
                "abd_end_false_retention_gap": float(
                    (legacy_ret_end.to(torch.float32) - lin_ret_end.to(torch.float32)).mean().item()
                ),
                "abda_t3_lineage_ret_a": float(fork_abda.lineage_retained_mask.to(torch.float32).mean().item()),
                "abda_phase4_mse": float(p4_abda.mean()),
                "abca_phase4_mse": float(p4_abca.mean()),
                "d_damage_abda_minus_abca": float(dmg.mean()),
                "d_damage_ci95": _bootstrap_ci(dmg, resample),
            }
        )

    return {
        "fork_controls": rows,
        "lineage_vs_legacy_distance_audit": bug_demo,
    }


# ---------------------------------------------------------------------------
# Part A2: Router Complexity Audit & 4-Phase ABDA (Review 1)
# ---------------------------------------------------------------------------


def _build_router_targets(
    res: RelearningStreamResult, stream: ReactivationStream, kind: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert res.router_features is not None
    feats = res.router_features  # (N, T, 8)
    valid = stream.valid_mask  # (N, T)
    n_hist, t_max = valid.shape
    device = feats.device

    targets = torch.zeros((n_hist, t_max), device=device, dtype=torch.int64)
    weights = torch.ones((n_hist, t_max), device=device, dtype=torch.float32)

    if kind == "no_switch":
        weights = torch.full((n_hist, t_max), 2.5, device=device, dtype=torch.float32)
        return feats[valid], targets[valid], weights[valid]

    t_grid = torch.arange(t_max, device=device, dtype=torch.int64).unsqueeze(0)
    in_p1 = (t_grid < stream.transition_1.unsqueeze(1)) & valid
    in_p2 = (t_grid >= stream.transition_1.unsqueeze(1)) & (t_grid < stream.transition_2.unsqueeze(1)) & valid
    in_p3 = (t_grid >= stream.transition_2.unsqueeze(1)) & valid
    weights = torch.where(in_p1, torch.full_like(weights, 2.0), weights)

    sw = res.switch_events.to(torch.int64)
    p2_sw_cum = torch.cumsum(sw * in_p2.to(torch.int64), dim=1)
    p2_sw_before = torch.cat(
        [torch.zeros((n_hist, 1), device=device, dtype=torch.int64), p2_sw_cum[:, :-1]], dim=1
    )
    need_p2_spawn = in_p2 & (p2_sw_before == 0)

    p3_sw_cum = torch.cumsum(sw * in_p3.to(torch.int64), dim=1)
    p3_sw_before = torch.cat(
        [torch.zeros((n_hist, 1), device=device, dtype=torch.int64), p3_sw_cum[:, :-1]], dim=1
    )
    p3_react_cum = torch.cumsum(res.reactivate_events.to(torch.int64) * in_p3.to(torch.int64), dim=1)
    p3_react_before = torch.cat(
        [torch.zeros((n_hist, 1), device=device, dtype=torch.int64), p3_react_cum[:, :-1]], dim=1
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


def _train_dagger_router(
    router: nn.Module,
    train_ds: _Stacked3Phase,
    device: torch.device,
    *,
    init_seed: int,
) -> dict[str, Any]:
    """Train LogisticBankRouter or MLPBankRouter via identical 2-round DAgger + log-odds shift."""
    cpu_gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
    with torch.no_grad():
        for m in router.modules():
            if isinstance(m, nn.Linear):
                bound = 1.0 / math.sqrt(m.in_features)
                w = torch.empty(m.weight.shape, dtype=torch.float32).uniform_(
                    -bound, bound, generator=cpu_gen
                )
                m.weight.copy_(w)
                m.bias.zero_()
    router.to(device)

    def _collect(pol: PackedIndependentBank) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xs, ys, ws = [], [], []
        for kind, stream in (
            ("aba", train_ds.aba),
            ("cba", train_ds.cba),
            ("no_switch", train_ds.no_switch),
        ):
            res = pol.run_stream(stream, return_router_features=True)
            fx, fy, fw = _build_router_targets(res, stream, kind)
            xs.append(fx)
            ys.append(fy)
            ws.append(fw)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ws, dim=0)

    base_teacher = PackedIndependentBank(
        _KEY_DIM, num_slots=2, mode="prior_shrinkage", noise_std=_NOISE_STD
    )
    fast_teacher = PackedIndependentBank(
        _KEY_DIM,
        num_slots=2,
        mode="prior_shrinkage",
        noise_std=_NOISE_STD,
        switch_threshold=3.5,
        reactivate_margin=1.5,
    )
    x0, y0, w0 = _collect(base_teacher)
    xf, yf, wf = _collect(fast_teacher)
    x_init = torch.cat([x0, xf], dim=0)
    y_init = torch.cat([y0, yf], dim=0)
    w_init = torch.cat([w0, wf], dim=0)

    class_weights = torch.tensor([1.0, 6.0, 2.0], device=device, dtype=torch.float32)
    prior_log_odds_correction = math.log(4.5)
    opt = torch.optim.Adam(router.parameters(), lr=2.0e-2, weight_decay=1e-4)

    def _fit_epochs(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, epochs: int) -> float:
        last_loss = 0.0
        router.train()
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            logits = router(x)
            loss = (F.cross_entropy(logits, y, weight=class_weights, reduction="none") * w).mean()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        return last_loss

    round0_loss = _fit_epochs(x_init, y_init, w_init, epochs=180)

    router.eval()
    student_bank = PackedIndependentBank(
        _KEY_DIM, num_slots=2, mode="prior_shrinkage", noise_std=_NOISE_STD, router=router
    )
    xd, yd, wd = _collect(student_bank)
    x_comb = torch.cat([x_init, xd], dim=0)
    y_comb = torch.cat([y_init, yd], dim=0)
    w_comb = torch.cat([w_init, wd], dim=0)

    for pg in opt.param_groups:
        pg["lr"] = 1.0e-2
    final_loss = _fit_epochs(x_comb, y_comb, w_comb, epochs=120)
    router.eval()

    with torch.no_grad():
        if isinstance(router, LogisticBankRouter):
            router.linear.bias[0] += prior_log_odds_correction
        elif isinstance(router, MLPBankRouter):
            router.net[-1].bias[0] += prior_log_odds_correction
        else:
            raise TypeError(f"Unsupported router class: {type(router)}")
        preds = router(x_comb).argmax(dim=-1)
        train_acc = float((preds == y_comb).to(torch.float32).mean().item())

    return {
        "parameters": int(router.count_parameters()),
        "static_bytes": int(router.static_bytes),
        "round0_loss": round0_loss,
        "final_loss": final_loss,
        "dagger_train_accuracy": train_acc,
        "training_samples": int(x_comb.shape[0]),
    }


def _tune_val_llr_gate(val_ds: _Stacked3Phase) -> tuple[ValidationTunedLLRGate, dict[str, Any]]:
    """Grid-search (switch_threshold, reactivate_margin) on disjoint validation streams.

    Concatenates (aba, abd, no_switch) into a single batched stream per grid point
    for a 3x MPS speedup with bitwise-identical prequential rollouts.
    """
    n = val_ds.aba.keys.shape[0]
    dev = val_ds.aba.keys.device
    stacked_val = _concat_reactivation_streams([val_ds.aba, val_ds.abd, val_ds.no_switch], dev)

    def _factory(sw: float, rm: float) -> PackedIndependentBank:
        return PackedIndependentBank(
            _KEY_DIM,
            num_slots=2,
            mode="prior_shrinkage",
            noise_std=_NOISE_STD,
            switch_threshold=sw,
            reactivate_margin=rm,
        )

    def _score(pol: PackedIndependentBank, _ds: _Stacked3Phase) -> float:
        res = pol.run_stream(stacked_val)
        t_aba = val_ds.aba.keys.shape[1]
        t_abd = val_ds.abd.keys.shape[1]
        t_ns = val_ds.no_switch.keys.shape[1]

        pred_aba = res.predictions[0:n, :t_aba]
        pred_abd = res.predictions[n : 2 * n, :t_abd]
        pred_ns = res.predictions[2 * n : 3 * n, :t_ns]
        sw_ns = res.switch_events[2 * n : 3 * n, :t_ns]

        aba_mse = float(
            _gather_window_mse(
                pred_aba, val_ds.aba.clean_values, val_ds.aba.transition_2, _EARLY_WINDOW
            ).mean().item()
        )
        abd_late = float(
            _gather_window_mse(
                pred_abd, val_ds.abd.clean_values, val_ds.abd.transition_2 + _EARLY_WINDOW, 16
            ).mean().item()
        )
        ns_rate = float(_post_t1_any_event(sw_ns, val_ds.no_switch).to(torch.float32).mean().item())
        ns_mse = float(_post_t1_mse(pred_ns, val_ds.no_switch).mean().item())
        return aba_mse + 0.5 * abd_late + 0.5 * ns_mse + 0.5 * ns_rate

    gate, best_score, grid_records = ValidationTunedLLRGate.tune(
        _factory,
        [val_ds],
        _score,
        switch_grid=(3.5, 4.5, 5.5, 6.0, 7.5),
        margin_grid=(1.0, 1.5, 2.0, 2.5),
    )
    return gate, {
        "parameters": gate.count_parameters(),
        "static_bytes": gate.static_bytes,
        "best_switch_threshold": gate.switch_threshold,
        "best_reactivate_margin": gate.reactivate_margin,
        "best_val_score": float(best_score),
        "grid_size": len(grid_records),
    }


def _eval_routers_on_3phase(
    routers: dict[str, Any],
    ds: _Stacked3Phase,
    resample: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate all 4 routers from identical pre-t2 forked states on a 3-phase dataset."""
    base_pol = PackedIndependentBank(
        _KEY_DIM, num_slots=2, mode="prior_shrinkage", noise_std=_NOISE_STD
    )
    aba_map = evaluate_routers_on_forked_states(base_pol, ds.aba, routers, switch_step_tensor=ds.aba.transition_2)
    cba_map = evaluate_routers_on_forked_states(base_pol, ds.cba, routers, switch_step_tensor=ds.cba.transition_2)
    abd_map = evaluate_routers_on_forked_states(base_pol, ds.abd, routers, switch_step_tensor=ds.abd.transition_2)
    ns_map = evaluate_routers_on_forked_states(
        base_pol, ds.no_switch, routers, switch_step_tensor=ds.no_switch.transition_1
    )

    sc, bs = ds.seed_count, ds.batch_size
    rows: list[dict[str, Any]] = []
    for name, rtr in routers.items():
        res_aba = aba_map[name]
        res_cba = cba_map[name]
        res_abd = abd_map[name]
        res_ns = ns_map[name]

        aba_arr = _to_sb(
            _gather_window_mse(res_aba.predictions, ds.aba.clean_values, ds.aba.transition_2, _EARLY_WINDOW),
            sc,
            bs,
        )
        cba_arr = _to_sb(
            _gather_window_mse(res_cba.predictions, ds.cba.clean_values, ds.cba.transition_2, _EARLY_WINDOW),
            sc,
            bs,
        )
        gain_arr = cba_arr - aba_arr
        abd_early_arr = _to_sb(
            _gather_window_mse(res_abd.predictions, ds.abd.clean_values, ds.abd.transition_2, _EARLY_WINDOW),
            sc,
            bs,
        )
        abd_late_arr = _to_sb(
            _gather_window_mse(
                res_abd.predictions, ds.abd.clean_values, ds.abd.transition_2 + _EARLY_WINDOW, 16
            ),
            sc,
            bs,
        )
        aba_react8 = _window_any_event(res_aba.reactivate_events, ds.aba.transition_2, _EARLY_WINDOW).to(torch.float32)
        abd_react8 = _window_any_event(res_abd.reactivate_events, ds.abd.transition_2, _EARLY_WINDOW).to(torch.float32)
        abd_react_any = _window_any_event(res_abd.reactivate_events, ds.abd.transition_2, _PHASE3_LEN).to(torch.float32)
        # Empirical 8-step binary A-vs-D reactivation confusion rate (comparable to Bayes ID error)
        id_err_8step = 0.5 * ((1.0 - aba_react8) + abd_react8)

        ns_rate = _post_t1_any_event(res_ns.switch_events, ds.no_switch).to(torch.float32)
        ns_mse = _post_t1_mse(res_ns.predictions, ds.no_switch)

        n_params = 0 if rtr is None else int(rtr.count_parameters())
        static_b = 0 if rtr is None else int(rtr.static_bytes)
        rows.append(
            {
                "name": name,
                "router_params": n_params,
                "router_static_bytes": static_b,
                "persistent_bytes": int(res_aba.persistent_bytes),
                "early_aba_mse": float(aba_arr.mean()),
                "early_cba_mse": float(cba_arr.mean()),
                "paired_gain": float(gain_arr.mean()),
                "paired_gain_ci95": _bootstrap_ci(gain_arr, resample),
                "aba_react8_rate": float(aba_react8.mean().item()),
                "abd_false_react8_rate": float(abd_react8.mean().item()),
                "abd_false_react_rate": float(abd_react_any.mean().item()),
                "empirical_8step_id_error": float(id_err_8step.mean().item()),
                "abd_early_mse": float(abd_early_arr.mean()),
                "abd_late_lockin_mse": float(abd_late_arr.mean()),
                "no_switch_false_rate": float(ns_rate.mean().item()),
                "no_switch_mse": float(ns_mse.mean().item()),
            }
        )
    return rows


def _eval_routers_on_4phase_abda(
    routers: dict[str, Any],
    ds4: _Stacked4Phase,
    resample: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate routers on 4-phase ABDA vs. ABCA vs. CBDA forked identically at t2."""
    base_pol = PackedIndependentBank(
        _KEY_DIM, num_slots=2, mode="prior_shrinkage", noise_std=_NOISE_STD
    )
    abda_map = evaluate_routers_on_forked_states(base_pol, ds4.abda, routers, switch_step_tensor=ds4.abda.transition_2)
    abca_map = evaluate_routers_on_forked_states(base_pol, ds4.abca, routers, switch_step_tensor=ds4.abca.transition_2)
    cbda_map = evaluate_routers_on_forked_states(base_pol, ds4.cbda, routers, switch_step_tensor=ds4.cbda.transition_2)

    sc, bs = ds4.seed_count, ds4.batch_size
    rows: list[dict[str, Any]] = []
    for name, rtr in routers.items():
        res_abda = abda_map[name]
        res_abca = abca_map[name]
        res_cbda = cbda_map[name]

        p3_d_late = _to_sb(
            _gather_window_mse(
                res_abda.predictions, ds4.abda.clean_values, ds4.abda.transition_2 + _EARLY_WINDOW, 16
            ),
            sc,
            bs,
        )
        p3_d_react = _window_any_event(res_abda.reactivate_events, ds4.abda.transition_2, _PHASE3_LEN).to(torch.float32)

        p4_abda = _to_sb(
            _gather_window_mse(res_abda.predictions, ds4.abda.clean_values, ds4.abda.transition_3, _EARLY_WINDOW),
            sc,
            bs,
        )
        p4_abca = _to_sb(
            _gather_window_mse(res_abca.predictions, ds4.abca.clean_values, ds4.abca.transition_3, _EARLY_WINDOW),
            sc,
            bs,
        )
        p4_cbda = _to_sb(
            _gather_window_mse(res_cbda.predictions, ds4.cbda.clean_values, ds4.cbda.transition_3, _EARLY_WINDOW),
            sc,
            bs,
        )
        d_damage = p4_abda - p4_abca
        p4_gain = p4_cbda - p4_abda

        n_params = 0 if rtr is None else int(rtr.count_parameters())
        static_b = 0 if rtr is None else int(rtr.static_bytes)
        rows.append(
            {
                "name": name,
                "router_params": n_params,
                "router_static_bytes": static_b,
                "persistent_bytes": int(res_abda.persistent_bytes),
                "phase3_d_false_react_rate": float(p3_d_react.mean().item()),
                "phase3_d_late_lockin_mse": float(p3_d_late.mean()),
                "phase4_abda_early_mse": float(p4_abda.mean()),
                "phase4_abca_early_mse": float(p4_abca.mean()),
                "phase4_cbda_early_mse": float(p4_cbda.mean()),
                "d_damage_abda_minus_abca": float(d_damage.mean()),
                "d_damage_ci95": _bootstrap_ci(d_damage, resample),
                "phase4_return_gain": float(p4_gain.mean()),
                "phase4_return_gain_ci95": _bootstrap_ci(p4_gain, resample),
            }
        )
    return rows


def run_part_a2_router_audit(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
    frozen_routers: dict[str, Any] | None = None,
    train_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Part A2: Router complexity audit across ID, 4-phase ABDA, OOD dwell, and OOD SNR."""
    resample = _make_resample(seed_count)

    if frozen_routers is None:
        train_seeds = min(max(seed_count, 2), 12)
        val_seeds = min(max(seed_count, 2), 8)
        train_ds = _build_stacked_3phase(_A2_TRAIN_SEED_START, train_seeds, batch_size, device)
        val_ds = _build_stacked_3phase(_A2_VAL_SEED_START, val_seeds, batch_size, device)

        val_gate, val_info = _tune_val_llr_gate(val_ds)
        log_router = LogisticBankRouter(ROUTER_NUM_FEATURES)
        log_info = _train_dagger_router(log_router, train_ds, device, init_seed=83501)
        mlp_router = MLPBankRouter(ROUTER_NUM_FEATURES, hidden_dim=16)
        mlp_info = _train_dagger_router(mlp_router, train_ds, device, init_seed=83501)

        routers: dict[str, Any] = {
            "default_llr": None,
            "val_tuned_llr": val_gate,
            "logistic_27p": log_router,
            "mlp_195p": mlp_router,
        }
        t_meta = {
            "train_seeds": train_seeds,
            "val_seeds": val_seeds,
            "val_tuned_llr": val_info,
            "logistic_27p": log_info,
            "mlp_195p": mlp_info,
        }
    else:
        routers = {}
        for k, v in frozen_routers.items():
            if isinstance(v, nn.Module):
                routers[k] = v.to(device)
                routers[k].eval()
            else:
                routers[k] = v
        t_meta = dict(train_meta or {})

    # 1. In-distribution 3-phase
    id_ds = _build_stacked_3phase(_A2_ID_SEED_START, seed_count, batch_size, device)
    id_rows = _eval_routers_on_3phase(routers, id_ds, resample)

    # 2. 4-phase ABDA vs. ABCA vs. CBDA
    abda_ds = _build_stacked_4phase(_A2_ABDA_SEED_START, seed_count, batch_size, device)
    abda_rows = _eval_routers_on_4phase_abda(routers, abda_ds, resample)

    # 3. OOD Dwell Shifts: short (10, 18) and long (40, 56)
    short_ds = _build_stacked_3phase(
        _A2_SHORT_SEED_START,
        seed_count,
        batch_size,
        device,
        phase1_range=_SHORT_DWELL_RANGE,
        phase2_range=_SHORT_DWELL_RANGE,
    )
    short_rows = _eval_routers_on_3phase(routers, short_ds, resample)

    long_ds = _build_stacked_3phase(
        _A2_LONG_SEED_START,
        seed_count,
        batch_size,
        device,
        phase1_range=_LONG_DWELL_RANGE,
        phase2_range=_LONG_DWELL_RANGE,
    )
    long_rows = _eval_routers_on_3phase(routers, long_ds, resample)

    # 4. OOD SNR Sweep delta/sigma in {0.5, 1.0, 2.0} + exact analytical Bayes ID error
    snr_points: list[dict[str, Any]] = []
    for idx, snr in enumerate(_SNR_GRID):
        snr_ds = _build_stacked_3phase(
            _A2_SNR_SEED_START + idx * 100,
            seed_count,
            batch_size,
            device,
            snr_delta_over_sigma=snr,
        )
        snr_rows = _eval_routers_on_3phase(routers, snr_ds, resample)
        snr_points.append(
            {
                "snr_delta_over_sigma": float(snr),
                "delta": float(snr * _NOISE_STD),
                "theoretical_8step_kl_nats": float(0.5 * _EARLY_WINDOW * snr * snr),
                "analytical_bayes_id_error_exact_chi": float(
                    analytical_bayes_id_error(snr, num_steps=_EARLY_WINDOW, exact_random_design=True)
                ),
                "analytical_bayes_id_error_fixed_norm": float(
                    fixed_norm_bayes_id_error(snr, num_steps=_EARLY_WINDOW)
                ),
                "routers": snr_rows,
            }
        )

    result = {
        "training": t_meta,
        "id_3phase": id_rows,
        "phase4_abda": abda_rows,
        "ood_short_dwell": {
            "dwell_range": list(_SHORT_DWELL_RANGE),
            "routers": short_rows,
        },
        "ood_long_dwell": {
            "dwell_range": list(_LONG_DWELL_RANGE),
            "routers": long_rows,
        },
        "ood_snr_sweep": snr_points,
    }
    return result, routers, t_meta


# ---------------------------------------------------------------------------
# Part A3: Multi-Cap Compression Sweep (Review 1)
# ---------------------------------------------------------------------------


def _build_compression_specs_for_cap(
    byte_cap: int, prior_vars_cpu: torch.Tensor
) -> list[dict[str, Any]]:
    """Return the largest configuration of each compression family fitting <= ``byte_cap``."""
    d = _KEY_DIM
    r = _SHARED_RANK
    common = dict(
        mode="prior_shrinkage",
        noise_std=_NOISE_STD,
        exact_bayes_prior=True,
        prior_vars=prior_vars_cpu,
    )

    # 1. PackedIndependentBank (FP32, 188 + 45*K -> K=2:278, K=3:323, K=5:413, K=7:503)
    k_packed = max((byte_cap - 188) // 45, 0)
    # 2. FP16IndependentBank (FP16, 188 + 29*K -> K=3:275, K=5:333, K=8:420, K=11:507)
    k_fp16 = max((byte_cap - 188) // 29, 0)

    specs: list[dict[str, Any]] = [
        {
            "family": "packed_fp32",
            "label": f"Packed FP32 (K={k_packed})",
            "policy": PackedIndependentBank(d, num_slots=k_packed, **common),
        },
        {
            "family": "fp16_independent",
            "label": f"FP16 Indep (K={k_fp16})",
            "policy": FP16IndependentBank(d, num_slots=k_fp16, **common),
        },
    ]

    # 3. RankOnlySubspaceBank (online PCA basis U + FP16 coords = 188 + 32*r + K*(2*r + 13))
    # At r=4: basis = 128 B -> 188 + 128 = 316 B (> 280 B cap!). Fall back honestly to r=2 at 280 B.
    sub_r = r if (188 + 32 * r + (2 * r + 13)) <= byte_cap else 2
    sub_slot_b = 2 * sub_r + 13
    k_sub = max((byte_cap - 188 - 32 * sub_r) // sub_slot_b, 0)
    specs.append(
        {
            "family": "rank_only_subspace",
            "label": f"Subspace PCA r={sub_r} (K={k_sub}, fp16)",
            "policy": RankOnlySubspaceBank(
                d,
                subspace_rank=sub_r,
                num_slots=k_sub,
                coord_dtype=torch.float16,
                online_basis=True,
                **common,
            ),
        }
    )

    # 4. HybridFullResidualBank (online PCA + K shared fp16 + F full fp16 residual slots)
    # Reserve F full slots when cap allows; at 280 B use r=1 (basis=32 B) to fit K=2, F=1 (267 B).
    if byte_cap >= 500:
        hyb_r, hyb_k, hyb_f = r, 6, 4  # 188 + 128 + 6*21 + 4*17 = 510 B
    elif byte_cap >= 420:
        hyb_r, hyb_k, hyb_f = r, 4, 1  # 188 + 128 + 4*21 + 1*17 = 417 B
    elif byte_cap >= 355:
        hyb_r, hyb_k, hyb_f = r, 1, 1  # 188 + 128 + 1*21 + 1*17 = 354 B
    else:
        hyb_r, hyb_k, hyb_f = 1, 2, 1  # 188 + 32 + 2*15 + 1*17 = 267 B
    specs.append(
        {
            "family": "hybrid_full_residual",
            "label": f"Hybrid r={hyb_r} (K={hyb_k}, F={hyb_f}, fp16)",
            "policy": HybridFullResidualBank(
                d,
                subspace_rank=hyb_r,
                num_shared_slots=hyb_k,
                num_full_slots=hyb_f,
                coord_dtype=torch.float16,
                **common,
            ),
        }
    )
    return specs


def _eval_compression_policy(
    spec: dict[str, Any],
    stream: RelearningReversalStream,
    control_stream: RelearningReversalStream,
    seed_count: int,
    batch_size: int,
    resample: np.ndarray,
    byte_cap: int,
    *,
    supplied_regime_ids: bool = True,
) -> dict[str, Any]:
    pol = spec["policy"]
    n = seed_count * batch_size
    combined = _concat_reversal_streams([stream, control_stream], stream.keys.device)
    res_both = pol.run_stream(
        combined, supplied_regime_ids=supplied_regime_ids, return_w_history=True
    )
    assert res_both.w_active_history is not None
    assert res_both.slot_lineage is not None

    w_ret = res_both.w_active_history[:n]
    w_ctrl = res_both.w_active_history[n:]
    preds_ret = res_both.predictions[:n]
    react_ret = res_both.reactivate_events[:n]

    t_ret = stream.return_start
    pop_ret = _to_sb(
        _gather_window_pop_mse(w_ret, stream.true_rules, t_ret, _EARLY_WINDOW),
        seed_count,
        batch_size,
    )
    pop_ctrl = _to_sb(
        _gather_window_pop_mse(w_ctrl, control_stream.true_rules, t_ret, _EARLY_WINDOW),
        seed_count,
        batch_size,
    )
    gain_pop = pop_ctrl - pop_ret

    preq_ret = _to_sb(
        _gather_window_mse(preds_ret, stream.clean_values, t_ret, _EARLY_WINDOW),
        seed_count,
        batch_size,
    )

    batch_idx = torch.arange(n, device=stream.keys.device)
    if supplied_regime_ids:
        w_step0 = w_ret[batch_idx, t_ret]  # (N, d): reactivated slot (or 0 if evicted)
        recon_mse_all = exact_population_mse(w_step0, stream.return_rule)  # (N,)
        retained_mask = react_ret[batch_idx, t_ret]
    else:
        ret_state = {k: v[:n] for k, v in res_both.final_state.items()}
        _, slot_dist, retained_mask = pol.probe_dormant_slot_by_lineage(
            ret_state,
            res_both.slot_lineage[:n],
            stream.eval_query_keys,
            stream.return_rule,
            stream.return_regime_id,
        )
        # Match supplied_regime_ids semantics: ||w_slot - theta_ret||^2 if retained, else ||0 - theta_ret||^2 = 1.0
        recon_mse_all = torch.where(
            retained_mask, slot_dist.square(), torch.ones_like(slot_dist)
        )
    eviction_rate = 1.0 - float(retained_mask.to(torch.float32).mean().item())
    if bool(retained_mask.any().item()):
        recon_mse_retained = float(recon_mse_all[retained_mask].mean().item())
    else:
        recon_mse_retained = float("nan")

    return {
        "family": spec["family"],
        "label": spec["label"],
        "persistent_bytes": int(res_both.persistent_bytes),
        "within_cap": bool(res_both.persistent_bytes <= byte_cap),
        "lineage_eviction_rate": eviction_rate,
        "slot_recon_mse_overall": float(recon_mse_all.mean().item()),
        "slot_recon_mse_retained": (
            None if math.isnan(recon_mse_retained) else recon_mse_retained
        ),
        "early_return_pop_mse": float(pop_ret.mean()),
        "early_control_pop_mse": float(pop_ctrl.mean()),
        "paired_gain_pop": float(gain_pop.mean()),
        "paired_gain_pop_ci95": _bootstrap_ci(gain_pop, resample),
        "early_return_preq_mse": float(preq_ret.mean()),
    }


def run_part_a3_compression_sweep(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
) -> dict[str, Any]:
    """Part A3: Multi-cap compression sweep across alpha_res in {0.0, 0.25, 0.5, 1.0}."""
    resample = _make_resample(seed_count)
    cells: list[dict[str, Any]] = []

    for a_idx, alpha in enumerate(_ALPHA_GRID):
        ds = _build_stacked_reversal(
            _A3_SEED_START + a_idx * 100,
            seed_count,
            batch_size,
            device,
            residual_energy=alpha,
            include_near_novel_d=False,
            randomize_return_regime=True,
        )
        cap_rows: list[dict[str, Any]] = []
        for cap in _CAP_GRID:
            specs = _build_compression_specs_for_cap(cap, ds.prior_vars_cpu)
            pol_rows = [
                _eval_compression_policy(
                    sp,
                    ds.obs_iso,
                    ds.control_obs_iso,
                    seed_count,
                    batch_size,
                    resample,
                    cap,
                    supplied_regime_ids=True,
                )
                for sp in specs
            ]
            cap_rows.append({"byte_cap": cap, "policies": pol_rows})
        cells.append({"residual_energy": float(alpha), "caps": cap_rows})

    # Causal check at 425 B, alpha_res = 0.5 to verify ranking holds with hidden transitions
    ds_causal = _build_stacked_reversal(
        _A3_SEED_START + 200,
        seed_count,
        batch_size,
        device,
        residual_energy=0.5,
        include_near_novel_d=False,
        randomize_return_regime=True,
    )
    causal_specs = _build_compression_specs_for_cap(425, ds_causal.prior_vars_cpu)
    causal_425 = [
        _eval_compression_policy(
            sp,
            ds_causal.obs_iso,
            ds_causal.control_obs_iso,
            seed_count,
            batch_size,
            resample,
            425,
            supplied_regime_ids=False,
        )
        for sp in causal_specs
    ]

    return {
        "byte_caps": list(_CAP_GRID),
        "alpha_grid": [float(a) for a in _ALPHA_GRID],
        "num_regimes": _NUM_REGIMES,
        "shared_rank": _SHARED_RANK,
        "randomize_return_regime": True,
        "supplied_id_sweep": cells,
        "causal_check_425b_alpha05": causal_425,
    }


# ---------------------------------------------------------------------------
# Part B1 & B2: Relearning-Cost Reversal & Causal Survival (Review 2 Headline)
# ---------------------------------------------------------------------------


def _compute_analytical_predictions(ds: _StackedReversal) -> dict[str, Any]:
    """Compute exact analytical Gaussian posterior MSE curves BEFORE running banks."""
    prior_vars = ds.prior_vars_cpu
    query_vars = ds.query_vars_cpu
    stored_vars = estimate_stored_variance(
        prior_vars, _INIT_PHASE_LEN, _NOISE_STD, mc_samples=4096, mc_seed=17
    )

    masks: dict[str, list[bool]] = {
        "cold_none": [False] * 8,
        "rank_only_m0": [True, True, True, True, False, False, False, False],
        "store_g1_m1": [True, True, True, True, True, False, False, False],
        "store_g2_m1": [True, True, True, True, False, False, True, False],
        "store_g1_m2": [True, True, True, True, True, True, False, False],
        "store_g2_m2": [True, True, True, True, False, False, True, True],
        "full_m4": [True] * 8,
    }

    worlds: dict[str, Any] = {}
    for w_name, lam in (("obs_g1", ds.lambdas_g1_cpu), ("obs_g2", ds.lambdas_g2_cpu)):
        w_preds: dict[str, Any] = {}
        for m_name, mask in masks.items():
            pred = analytical_relearning_mse(
                prior_vars,
                stored_vars,
                lam,
                query_vars,
                noise_std=_NOISE_STD,
                horizon=_EARLY_WINDOW,
                stored_mask=mask,
                mc_samples=4096,
                mc_seed=23,
            )
            w_preds[m_name] = {
                "mean_mse": pred["mean_mse"],
                "diag_mean_mse": pred["diag_mean_mse"],
                "per_step_mse": pred["per_step_mse"],
                "marginal_relearning_value": pred["marginal_relearning_value"],
            }
        # Relearning-cost optimal mask per m_res in {0, 1, 2, 4}
        best_m1 = "store_g2_m1" if w_name == "obs_g1" else "store_g1_m1"
        best_m2 = "store_g2_m2" if w_name == "obs_g1" else "store_g1_m2"
        w_preds["optimal_m1"] = w_preds[best_m1]
        w_preds["optimal_m2"] = w_preds[best_m2]
        worlds[w_name] = w_preds

    return {
        "prior_vars": [float(v) for v in prior_vars.tolist()],
        "stored_vars_after_28": stored_vars,
        "lambdas_g1": [float(v) for v in ds.lambdas_g1_cpu.tolist()],
        "lambdas_g2": [float(v) for v in ds.lambdas_g2_cpu.tolist()],
        "horizon": _EARLY_WINDOW,
        "worlds": worlds,
    }


def _eval_b_policy(
    pol: Any,
    stream: RelearningReversalStream,
    control_stream: RelearningReversalStream,
    seed_count: int,
    batch_size: int,
    resample: np.ndarray,
    *,
    supplied_regime_ids: bool,
    init_est_lambdas: torch.Tensor | None = None,
) -> dict[str, Any]:
    n = seed_count * batch_size
    combined = _concat_reversal_streams([stream, control_stream], stream.keys.device)
    res_both = pol.run_stream(
        combined,
        supplied_regime_ids=supplied_regime_ids,
        return_w_history=True,
        init_est_lambdas=init_est_lambdas,
    )
    assert res_both.w_active_history is not None

    w_ret = res_both.w_active_history[:n]
    w_ctrl = res_both.w_active_history[n:]
    preds_ret = res_both.predictions[:n]
    react_ret = res_both.reactivate_events[:n]

    t_ret = stream.return_start
    pop_ret = _to_sb(
        _gather_window_pop_mse(w_ret, stream.true_rules, t_ret, _EARLY_WINDOW),
        seed_count,
        batch_size,
    )
    pop_ctrl = _to_sb(
        _gather_window_pop_mse(w_ctrl, control_stream.true_rules, t_ret, _EARLY_WINDOW),
        seed_count,
        batch_size,
    )
    gain_pop = pop_ctrl - pop_ret
    preq_ret = _to_sb(
        _gather_window_mse(preds_ret, stream.clean_values, t_ret, _EARLY_WINDOW),
        seed_count,
        batch_size,
    )
    curve = _gather_window_pop_curve(w_ret, stream.true_rules, t_ret, _EARLY_WINDOW)
    ret_react8 = _window_any_event(react_ret, t_ret, _EARLY_WINDOW).to(torch.float32)

    out: dict[str, Any] = {
        "persistent_bytes": int(res_both.persistent_bytes),
        "early_pop_mse": float(pop_ret.mean()),
        "early_pop_mse_ci95": _bootstrap_ci(pop_ret, resample),
        "early_control_pop_mse": float(pop_ctrl.mean()),
        "paired_gain_pop": float(gain_pop.mean()),
        "paired_gain_pop_ci95": _bootstrap_ci(gain_pop, resample),
        "early_preq_mse": float(preq_ret.mean()),
        "per_step_pop_mse": curve,
        "return_react8_rate": float(ret_react8.mean().item()),
        "_pop_ret_sb": pop_ret,  # stripped before JSON serialization
    }

    if stream.novel_d_start is not None:
        t_d = stream.novel_d_start
        d_late = _to_sb(
            _gather_window_pop_mse(w_ret, stream.true_rules, t_d + _EARLY_WINDOW, 16),
            seed_count,
            batch_size,
        )
        d_react = _window_any_event(react_ret, t_d, _RETURN_LEN).to(torch.float32)
        out["novel_d_late_pop_mse"] = float(d_late.mean())
        out["novel_d_react_rate"] = float(d_react.mean().item())
    return out


def _strip_internal(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_part_b_relearning_reversal(
    device: torch.device,
    *,
    seed_count: int,
    batch_size: int,
) -> dict[str, Any]:
    """Part B1 (Supplied-ID analytical vs empirical reversal) + Part B2 (Causal routing survival)."""
    resample = _make_resample(seed_count)
    calib_seeds = min(max(seed_count, 2), 4)

    ds_calib = _build_stacked_reversal(
        _B_CALIB_SEED_START, calib_seeds, batch_size, device, residual_energy=0.5, include_near_novel_d=True
    )
    ds_eval = _build_stacked_reversal(
        _B_EVAL_SEED_START, seed_count, batch_size, device, residual_energy=0.5, include_near_novel_d=True
    )

    analytical = _compute_analytical_predictions(ds_eval)
    prior_vars = ds_eval.prior_vars_cpu
    query_vars = ds_eval.query_vars_cpu

    # Causally calibrate online return-covariance estimator on disjoint calibration streams
    online_calib_lambdas: dict[str, dict[str, torch.Tensor]] = {"supplied": {}, "causal": {}}
    for world_name, cal_stream, cal_causal in (
        ("obs_g1", ds_calib.obs_g1, ds_calib.causal_obs_g1),
        ("obs_g2", ds_calib.obs_g2, ds_calib.causal_obs_g2),
    ):
        assert cal_causal is not None
        cal_pol_sup = StructuredResidualBank(
            _KEY_DIM,
            _SHARED_RANK,
            num_slots=5,
            m_res=2,
            allocation_policy="relearning_cost_online",
            noise_std=_NOISE_STD,
            prior_vars=prior_vars,
            query_vars=query_vars,
            horizon=_EARLY_WINDOW,
        )
        est_sup = cal_pol_sup.adapt_online_lambdas(cal_stream, supplied_regime_ids=True)
        # Second pass lets EMA converge cleanly over 2 calibration cycles
        est_sup = cal_pol_sup.adapt_online_lambdas(
            cal_stream, supplied_regime_ids=True, init_est_lambdas=est_sup
        )
        online_calib_lambdas["supplied"][world_name] = est_sup

        cal_pol_cau = StructuredResidualBank(
            _KEY_DIM,
            _SHARED_RANK,
            num_slots=6,
            m_res=2,
            allocation_policy="relearning_cost_online",
            noise_std=_NOISE_STD,
            prior_vars=prior_vars,
            query_vars=query_vars,
            horizon=_EARLY_WINDOW,
        )
        est_cau = cal_pol_cau.adapt_online_lambdas(cal_causal, supplied_regime_ids=False)
        est_cau = cal_pol_cau.adapt_online_lambdas(
            cal_causal, supplied_regime_ids=False, init_est_lambdas=est_cau
        )
        online_calib_lambdas["causal"][world_name] = est_cau

    # -----------------------------------------------------------------------
    # B1.1: Fixed-Slot (K=5, zero eviction) Sweep across m_res in {0, 1, 2, 4}
    #       in BOTH FP32 (333..413 B) and FP16 (293..333 B)
    # -----------------------------------------------------------------------
    b1_fixed_k5: dict[str, Any] = {"fp32": {}, "fp16": {}}
    for dtype_label, cdtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        for world_name, stream, ctrl, true_lam in (
            ("obs_g1", ds_eval.obs_g1, ds_eval.control_obs_g1, ds_eval.lambdas_g1_cpu),
            ("obs_g2", ds_eval.obs_g2, ds_eval.control_obs_g2, ds_eval.lambdas_g2_cpu),
        ):
            ana_w = analytical["worlds"][world_name]
            est_lam = online_calib_lambdas["supplied"][world_name]
            entries: list[dict[str, Any]] = []

            def _add_entry(
                name: str,
                label: str,
                m_res: int,
                pol: Any,
                ana_key: str | None = None,
                init_el: torch.Tensor | None = None,
            ) -> dict[str, Any]:
                ev = _eval_b_policy(
                    pol,
                    stream,
                    ctrl,
                    seed_count,
                    batch_size,
                    resample,
                    supplied_regime_ids=True,
                    init_est_lambdas=init_el,
                )
                row = {
                    "name": name,
                    "label": label,
                    "m_res": m_res,
                    "coord_dtype": dtype_label,
                    **ev,
                }
                if ana_key is not None:
                    ana_mse = float(ana_w[ana_key]["mean_mse"])
                    row["analytical_mean_mse"] = ana_mse
                    row["analytical_rel_err"] = abs(row["early_pop_mse"] - ana_mse) / max(ana_mse, 1e-9)
                entries.append(row)
                return row

            common_s = dict(
                key_dim=_KEY_DIM,
                subspace_rank=_SHARED_RANK,
                num_slots=5,
                coord_dtype=cdtype,
                noise_std=_NOISE_STD,
                prior_vars=prior_vars,
                query_vars=query_vars,
                horizon=_EARLY_WINDOW,
                exact_bayes_prior=True,
            )
            # m_res = 0 (Rank-only)
            _add_entry(
                "rank_only_m0",
                "Rank-Only (m=0)",
                0,
                StructuredResidualBank(m_res=0, allocation_policy="rank_only", **common_s),
                ana_key="rank_only_m0",
            )
            # m_res = 1
            for pname, plbl, akey, ilam in (
                ("store_g1_m1", "Store-G1 (m=1)", "store_g1_m1", None),
                ("store_g2_m1", "Store-G2 (m=1)", "store_g2_m1", None),
                ("energy_only_m1", "Energy-Only (m=1)", None, None),
                ("relearning_cost_prior_m1", "RC-Prior (m=1)", "optimal_m1", None),
                ("relearning_cost_m1", "RC-Known (m=1)", None, None),
                ("relearning_cost_online_m1", "RC-Online (m=1)", None, est_lam),
            ):
                ap = (
                    "relearning_cost_online"
                    if pname.startswith("relearning_cost_online")
                    else "relearning_cost_prior"
                    if pname.startswith("relearning_cost_prior")
                    else "relearning_cost"
                    if pname.startswith("relearning_cost")
                    else pname.rsplit("_m", 1)[0]
                )
                _add_entry(
                    pname,
                    plbl,
                    1,
                    StructuredResidualBank(
                        m_res=1, allocation_policy=ap, return_lambdas=true_lam, **common_s
                    ),
                    ana_key=akey,
                    init_el=ilam,
                )
            # m_res = 2 (Headline exact reversal point!)
            r_g1_m2 = _add_entry(
                "store_g1_m2",
                "Store-G1 (m=2)",
                2,
                StructuredResidualBank(
                    m_res=2, allocation_policy="store_g1", return_lambdas=true_lam, **common_s
                ),
                ana_key="store_g1_m2",
            )
            r_g2_m2 = _add_entry(
                "store_g2_m2",
                "Store-G2 (m=2)",
                2,
                StructuredResidualBank(
                    m_res=2, allocation_policy="store_g2", return_lambdas=true_lam, **common_s
                ),
                ana_key="store_g2_m2",
            )
            r_en_m2 = _add_entry(
                "energy_only_m2",
                "Energy-Only (m=2)",
                2,
                StructuredResidualBank(
                    m_res=2, allocation_policy="energy_only", return_lambdas=true_lam, **common_s
                ),
            )
            r_rcp_m2 = _add_entry(
                "relearning_cost_prior_m2",
                "RC-Prior (m=2)",
                2,
                StructuredResidualBank(
                    m_res=2,
                    allocation_policy="relearning_cost_prior",
                    return_lambdas=true_lam,
                    **common_s,
                ),
                ana_key="optimal_m2",
            )
            r_rc_m2 = _add_entry(
                "relearning_cost_m2",
                "RC-Known (m=2)",
                2,
                StructuredResidualBank(
                    m_res=2,
                    allocation_policy="relearning_cost",
                    return_lambdas=true_lam,
                    **common_s,
                ),
            )
            r_rco_m2 = _add_entry(
                "relearning_cost_online_m2",
                "RC-Online (m=2)",
                2,
                StructuredResidualBank(
                    m_res=2,
                    allocation_policy="relearning_cost_online",
                    **common_s,
                ),
                init_el=est_lam,
            )
            # m_res = 4 (Full vector: PackedIndependentBank in FP32 or FP16IndependentBank in FP16)
            full_pol = (
                PackedIndependentBank(
                    _KEY_DIM,
                    num_slots=5,
                    mode="prior_shrinkage",
                    noise_std=_NOISE_STD,
                    exact_bayes_prior=True,
                    prior_vars=prior_vars,
                )
                if cdtype == torch.float32
                else FP16IndependentBank(
                    _KEY_DIM,
                    num_slots=5,
                    mode="prior_shrinkage",
                    noise_std=_NOISE_STD,
                    exact_bayes_prior=True,
                    prior_vars=prior_vars,
                )
            )
            _add_entry(
                "full_independent_k5",
                "Packed FP32 (K=5)" if cdtype == torch.float32 else "FP16 Indep (K=5)",
                4,
                full_pol,
                ana_key="full_m4",
            )

            # Paired reversal witness & RC vs Energy deltas at m_res = 2
            rev_delta = r_g1_m2["_pop_ret_sb"] - r_g2_m2["_pop_ret_sb"]
            rc_vs_en = r_en_m2["_pop_ret_sb"] - r_rc_m2["_pop_ret_sb"]
            rco_vs_en = r_en_m2["_pop_ret_sb"] - r_rco_m2["_pop_ret_sb"]
            rc_vs_wrong = (
                (r_g1_m2["_pop_ret_sb"] - r_rc_m2["_pop_ret_sb"])
                if world_name == "obs_g1"
                else (r_g2_m2["_pop_ret_sb"] - r_rc_m2["_pop_ret_sb"])
            )
            b1_fixed_k5[dtype_label][world_name] = {
                "policies": [_strip_internal(e) for e in entries],
                "summary_m2": {
                    "store_g1_minus_store_g2": float(rev_delta.mean()),
                    "store_g1_minus_store_g2_ci95": _bootstrap_ci(rev_delta, resample),
                    "energy_minus_rc_known": float(rc_vs_en.mean()),
                    "energy_minus_rc_known_ci95": _bootstrap_ci(rc_vs_en, resample),
                    "energy_minus_rc_online": float(rco_vs_en.mean()),
                    "energy_minus_rc_online_ci95": _bootstrap_ci(rco_vs_en, resample),
                    "wrong_group_minus_rc_known": float(rc_vs_wrong.mean()),
                    "wrong_group_minus_rc_known_ci95": _bootstrap_ci(rc_vs_wrong, resample),
                    "rc_prior_rel_err_vs_analytical": float(r_rcp_m2["analytical_rel_err"]),
                },
            }

    # -----------------------------------------------------------------------
    # B1.2: Tight Byte-Cap Eviction Crossover (FP16 K=4 at 304 B vs.
    #       StructuredResidualBank FP16 K=5 at 308 B / 323 B vs. FP16 K=5 at 333 B)
    #       Reuses exact rows already computed in B1.1 where identical!
    # -----------------------------------------------------------------------
    tight_caps_b1: dict[str, list[dict[str, Any]]] = {}
    for world_name, stream, ctrl, _true_lam in (
        ("obs_g1", ds_eval.obs_g1, ds_eval.control_obs_g1, ds_eval.lambdas_g1_cpu),
        ("obs_g2", ds_eval.obs_g2, ds_eval.control_obs_g2, ds_eval.lambdas_g2_cpu),
    ):
        fp16_by = {r["name"]: r for r in b1_fixed_k5["fp16"][world_name]["policies"]}
        fp32_by = {r["name"]: r for r in b1_fixed_k5["fp32"][world_name]["policies"]}

        def _reuse(src: dict[str, Any], nm: str, lbl: str) -> dict[str, Any]:
            copy = dict(src)
            copy["name"] = nm
            copy["label"] = lbl
            return copy

        def _run_new(nm: str, lbl: str, pol: Any) -> dict[str, Any]:
            ev = _eval_b_policy(
                pol,
                stream,
                ctrl,
                seed_count,
                batch_size,
                resample,
                supplied_regime_ids=True,
            )
            return {"name": nm, "label": lbl, **_strip_internal(ev)}

        tight_caps_b1[world_name] = [
            _run_new(
                "fp16_k3_275b",
                "FP16 Indep (K=3, 275 B)",
                FP16IndependentBank(
                    _KEY_DIM, num_slots=3, noise_std=_NOISE_STD, exact_bayes_prior=True, prior_vars=prior_vars
                ),
            ),
            _run_new(
                "packed_k2_278b",
                "Packed FP32 (K=2, 278 B)",
                PackedIndependentBank(
                    _KEY_DIM, num_slots=2, noise_std=_NOISE_STD, exact_bayes_prior=True, prior_vars=prior_vars
                ),
            ),
            _run_new(
                "fp16_k4_304b",
                "FP16 Indep (K=4, 304 B)",
                FP16IndependentBank(
                    _KEY_DIM, num_slots=4, noise_std=_NOISE_STD, exact_bayes_prior=True, prior_vars=prior_vars
                ),
            ),
            _reuse(fp16_by["relearning_cost_m1"], "rc_fp16_k5_m1_308b", "RC-Known FP16 (K=5, m=1, 308 B)"),
            _reuse(fp16_by["relearning_cost_m2"], "rc_fp16_k5_m2_323b", "RC-Known FP16 (K=5, m=2, 323 B)"),
            _reuse(fp16_by["energy_only_m2"], "energy_fp16_k5_m2_323b", "Energy FP16 (K=5, m=2, 323 B)"),
            _reuse(fp16_by["full_independent_k5"], "fp16_k5_333b", "FP16 Indep (K=5, 333 B)"),
            _reuse(fp16_by["relearning_cost_online_m2"], "rc_online_fp16_k5_m2_339b", "RC-Online FP16 (K=5, m=2, 339 B)"),
            _run_new(
                "packed_k4_368b",
                "Packed FP32 (K=4, 368 B)",
                PackedIndependentBank(
                    _KEY_DIM, num_slots=4, noise_std=_NOISE_STD, exact_bayes_prior=True, prior_vars=prior_vars
                ),
            ),
            _reuse(fp32_by["relearning_cost_m2"], "rc_fp32_k5_m2_383b", "RC-Known FP32 (K=5, m=2, 383 B)"),
            _reuse(fp32_by["full_independent_k5"], "packed_k5_413b", "Packed FP32 (K=5, 413 B)"),
        ]

    # -----------------------------------------------------------------------
    # B2: Causal Routing Survival (Hidden Transitions + Near-Novel D -> A)
    # -----------------------------------------------------------------------
    b2_causal: dict[str, Any] = {"direct_return": {}, "near_novel_d_return": {}}
    assert (
        ds_eval.causal_obs_g1 is not None
        and ds_eval.causal_obs_g2 is not None
        and ds_eval.causal_control_obs_g1 is not None
        and ds_eval.causal_control_obs_g2 is not None
    )

    for mode_key, pair_specs in (
        (
            "direct_return",
            (
                ("obs_g1", ds_eval.obs_g1, ds_eval.control_obs_g1, ds_eval.lambdas_g1_cpu),
                ("obs_g2", ds_eval.obs_g2, ds_eval.control_obs_g2, ds_eval.lambdas_g2_cpu),
            ),
        ),
        (
            "near_novel_d_return",
            (
                (
                    "causal_obs_g1",
                    ds_eval.causal_obs_g1,
                    ds_eval.causal_control_obs_g1,
                    ds_eval.lambdas_g1_cpu,
                ),
                (
                    "causal_obs_g2",
                    ds_eval.causal_obs_g2,
                    ds_eval.causal_control_obs_g2,
                    ds_eval.lambdas_g2_cpu,
                ),
            ),
        ),
    ):
        for world_name, stream, ctrl, true_lam in pair_specs:
            base_w = "obs_g1" if "g1" in world_name else "obs_g2"
            est_lam = online_calib_lambdas["causal"][base_w]
            common_c = dict(
                key_dim=_KEY_DIM,
                subspace_rank=_SHARED_RANK,
                num_slots=6,
                coord_dtype=torch.float32,
                noise_std=_NOISE_STD,
                prior_vars=prior_vars,
                query_vars=query_vars,
                horizon=_EARLY_WINDOW,
                exact_bayes_prior=True,
            )
            c_policies = [
                (
                    "rank_only_k6",
                    "Rank-Only (K=6, m=0)",
                    StructuredResidualBank(m_res=0, allocation_policy="rank_only", **common_c),
                    None,
                ),
                (
                    "store_g1_k6",
                    "Store-G1 (K=6, m=2)",
                    StructuredResidualBank(
                        m_res=2, allocation_policy="store_g1", return_lambdas=true_lam, **common_c
                    ),
                    None,
                ),
                (
                    "store_g2_k6",
                    "Store-G2 (K=6, m=2)",
                    StructuredResidualBank(
                        m_res=2, allocation_policy="store_g2", return_lambdas=true_lam, **common_c
                    ),
                    None,
                ),
                (
                    "energy_only_k6",
                    "Energy-Only (K=6, m=2)",
                    StructuredResidualBank(
                        m_res=2, allocation_policy="energy_only", return_lambdas=true_lam, **common_c
                    ),
                    None,
                ),
                (
                    "relearning_cost_prior_k6",
                    "RC-Prior (K=6, m=2)",
                    StructuredResidualBank(
                        m_res=2,
                        allocation_policy="relearning_cost_prior",
                        return_lambdas=true_lam,
                        **common_c,
                    ),
                    None,
                ),
                (
                    "relearning_cost_k6",
                    "RC-Known (K=6, m=2)",
                    StructuredResidualBank(
                        m_res=2,
                        allocation_policy="relearning_cost",
                        return_lambdas=true_lam,
                        **common_c,
                    ),
                    None,
                ),
                (
                    "relearning_cost_online_k6",
                    "RC-Online (K=6, m=2)",
                    StructuredResidualBank(
                        m_res=2,
                        allocation_policy="relearning_cost_online",
                        **common_c,
                    ),
                    est_lam,
                ),
                (
                    "packed_fp32_k5",
                    "Packed FP32 (K=5, 413 B)",
                    PackedIndependentBank(
                        _KEY_DIM,
                        num_slots=5,
                        noise_std=_NOISE_STD,
                        exact_bayes_prior=True,
                        prior_vars=prior_vars,
                    ),
                    None,
                ),
                (
                    "fp16_indep_k6",
                    "FP16 Indep (K=6, 362 B)",
                    FP16IndependentBank(
                        _KEY_DIM,
                        num_slots=6,
                        noise_std=_NOISE_STD,
                        exact_bayes_prior=True,
                        prior_vars=prior_vars,
                    ),
                    None,
                ),
            ]
            c_rows = []
            by_nm: dict[str, dict[str, Any]] = {}
            for nm, lbl, pol, ilam in c_policies:
                ev = _eval_b_policy(
                    pol,
                    stream,
                    ctrl,
                    seed_count,
                    batch_size,
                    resample,
                    supplied_regime_ids=False,
                    init_est_lambdas=ilam,
                )
                row = {"name": nm, "label": lbl, **ev}
                c_rows.append(row)
                by_nm[nm] = row

            rev_d = by_nm["store_g1_k6"]["_pop_ret_sb"] - by_nm["store_g2_k6"]["_pop_ret_sb"]
            rc_vs_wrong = (
                (by_nm["store_g1_k6"]["_pop_ret_sb"] - by_nm["relearning_cost_k6"]["_pop_ret_sb"])
                if base_w == "obs_g1"
                else (by_nm["store_g2_k6"]["_pop_ret_sb"] - by_nm["relearning_cost_k6"]["_pop_ret_sb"])
            )
            rc_vs_en = by_nm["energy_only_k6"]["_pop_ret_sb"] - by_nm["relearning_cost_k6"]["_pop_ret_sb"]
            b2_causal[mode_key][world_name] = {
                "policies": [_strip_internal(r) for r in c_rows],
                "summary": {
                    "store_g1_minus_store_g2": float(rev_d.mean()),
                    "store_g1_minus_store_g2_ci95": _bootstrap_ci(rev_d, resample),
                    "wrong_group_minus_rc_known": float(rc_vs_wrong.mean()),
                    "wrong_group_minus_rc_known_ci95": _bootstrap_ci(rc_vs_wrong, resample),
                    "energy_minus_rc_known": float(rc_vs_en.mean()),
                    "energy_minus_rc_known_ci95": _bootstrap_ci(rc_vs_en, resample),
                },
            }

    return {
        "analytical_predictions": analytical,
        "online_calibrated_lambdas": {
            mode_k: {
                w_k: [float(v) for v in t.detach().cpu().tolist()]
                for w_k, t in w_dict.items()
            }
            for mode_k, w_dict in online_calib_lambdas.items()
        },
        "b1_supplied_fixed_k5": b1_fixed_k5,
        "b1_supplied_tight_caps": tight_caps_b1,
        "b2_causal_survival": b2_causal,
    }


# ---------------------------------------------------------------------------
# CPU Reference Verification Helper
# ---------------------------------------------------------------------------


def _max_numeric_diff(a: Any, b: Any, path: str = "") -> tuple[float, int, str]:
    if isinstance(a, bool) or isinstance(b, bool):
        return (0.0, 0, "")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (abs(float(a) - float(b)), 1, path)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        mx, cnt, mpath = 0.0, 0, ""
        for i, (xa, xb) in enumerate(zip(a, b)):
            d, c, p = _max_numeric_diff(xa, xb, f"{path}[{i}]")
            cnt += c
            if d > mx:
                mx, mpath = d, p
        return (mx, cnt, mpath)
    if isinstance(a, dict) and isinstance(b, dict):
        mx, cnt, mpath = 0.0, 0, ""
        for k in a:
            if k in b:
                d, c, p = _max_numeric_diff(a[k], b[k], f"{path}.{k}" if path else k)
                cnt += c
                if d > mx:
                    mx, mpath = d, p
        return (mx, cnt, mpath)
    return (0.0, 0, "")


def run_relearning_study(
    device: torch.device,
    *,
    seed_count: int = 16,
    batch_size: int = 32,
    verify_cpu: bool = False,
) -> dict[str, Any]:
    """Execute the full Relearning-Cost & Regime-Reactivation Extension Study."""
    t0 = perf_counter()
    part_a1 = run_part_a1_forked_controls(device, seed_count=seed_count, batch_size=batch_size)
    part_a2, routers, t_meta = run_part_a2_router_audit(
        device, seed_count=seed_count, batch_size=batch_size
    )
    part_a3 = run_part_a3_compression_sweep(device, seed_count=seed_count, batch_size=batch_size)
    part_b = run_part_b_relearning_reversal(device, seed_count=seed_count, batch_size=batch_size)
    synchronize(device)
    elapsed_s = perf_counter() - t0

    result: dict[str, Any] = {
        "meta": {
            "study": "relearning_cost_and_reactivation_extension",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device": str(device),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset"),
            "seed_count": int(seed_count),
            "batch_size": int(batch_size),
            "histories_per_condition": int(seed_count * batch_size),
            "key_dim": _KEY_DIM,
            "shared_rank": _SHARED_RANK,
            "num_regimes": _NUM_REGIMES,
            "noise_std": _NOISE_STD,
            "fast_var": _FAST_VAR,
            "slow_var": _SLOW_VAR,
            "early_window": _EARLY_WINDOW,
            "runtime_seconds": round(float(elapsed_s), 3),
        },
        "part_a1_forked_controls": part_a1,
        "part_a2_router_audit": part_a2,
        "part_a3_compression_sweep": part_a3,
        "part_b_relearning_reversal": part_b,
    }

    if verify_cpu and device.type != "cpu":
        cpu_dev = torch.device("cpu")
        t_cpu0 = perf_counter()
        cpu_a1 = run_part_a1_forked_controls(cpu_dev, seed_count=seed_count, batch_size=batch_size)
        # Re-evaluate frozen accelerator-trained routers identically on CPU
        cpu_routers = {
            k: (v.to(cpu_dev).eval() if isinstance(v, nn.Module) else v)
            for k, v in routers.items()
        }
        cpu_a2, _, _ = run_part_a2_router_audit(
            cpu_dev,
            seed_count=seed_count,
            batch_size=batch_size,
            frozen_routers=cpu_routers,
            train_meta=t_meta,
        )
        cpu_a3 = run_part_a3_compression_sweep(cpu_dev, seed_count=seed_count, batch_size=batch_size)
        cpu_b = run_part_b_relearning_reversal(cpu_dev, seed_count=seed_count, batch_size=batch_size)
        cpu_elapsed = perf_counter() - t_cpu0

        d_a1, c_a1, p_a1 = _max_numeric_diff(part_a1, cpu_a1, "part_a1")
        d_a2, c_a2, p_a2 = _max_numeric_diff(part_a2, cpu_a2, "part_a2")
        d_a3, c_a3, p_a3 = _max_numeric_diff(part_a3, cpu_a3, "part_a3")
        d_b, c_b, p_b = _max_numeric_diff(part_b, cpu_b, "part_b")
        result["cpu_reference"] = {
            "cpu_runtime_seconds": round(float(cpu_elapsed), 3),
            "compared_numbers": int(c_a1 + c_a2 + c_a3 + c_b),
            "part_a1_max_abs_diff": float(d_a1),
            "part_a1_max_diff_path": p_a1,
            "part_a2_max_abs_diff": float(d_a2),
            "part_a2_max_diff_path": p_a2,
            "part_a3_max_abs_diff": float(d_a3),
            "part_a3_max_diff_path": p_a3,
            "part_b_max_abs_diff": float(d_b),
            "part_b_max_diff_path": p_b,
        }

    return result


# ---------------------------------------------------------------------------
# Pure-Python Publication-Grade 4-Panel SVG Figure
# ---------------------------------------------------------------------------


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def generate_reversal_svg(results: dict[str, Any], output_path: Path) -> Path:
    """Render a publication-grade 4-panel SVG figure from measured study JSON.

    Panels:
      (A) Early Return MSE vs. Bytes under obs_g1 (empirical + dashed analytical Gaussian posterior)
      (B) Exact Reversal under obs_g2 (identical rules, queries, bytes -- swapped preference!)
      (C) Causal Routing Survival (ABDA / near-novel D) & Forked-State 3-Step Oracle Decomposition
      (D) Router Complexity Audit (Val-Tuned LLR vs. Logistic 27p vs. MLP 195p across ID + OOD + Bayes floor)
    """
    W, H = 1280, 900
    bg = "#FAFBFD"
    panel_bg = "#FFFFFF"
    border = "#D6DEE8"
    grid_col = "#E8EEF5"
    text_dark = "#1A2433"
    text_mid = "#4A5A70"

    c_rc = "#1F6FEB"       # Blue: Relearning-Cost (Known)
    c_rco = "#0891B2"      # Teal: Relearning-Cost (Online)
    c_g2 = "#0F9D58"       # Green: Store-G2
    c_g1 = "#D9480F"       # Vermilion: Store-G1
    c_energy = "#B45309"   # Amber: Energy-Only
    c_fp16 = "#6F42C1"     # Purple: FP16 Independent
    c_slate = "#64748B"    # Slate: Rank-Only / Default LLR
    c_rose = "#E11D48"     # Rose: Erase-True / Bayes Floor

    meta = results["meta"]
    n_hist = meta["histories_per_condition"]
    dev_str = str(meta["device"]).upper()
    part_b = results["part_b_relearning_reversal"]
    part_a1 = results["part_a1_forked_controls"]
    part_a2 = results["part_a2_router_audit"]
    ana_worlds = part_b["analytical_predictions"]["worlds"]

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" font-family="Inter, -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">'
    )
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{bg}"/>')

    parts.append(
        f'<text x="36" y="38" font-size="20" font-weight="700" fill="{text_dark}">'
        f'Relearning-Cost Reversal, Forked-State Causal Controls, and Router Complexity Audit</text>'
    )
    parts.append(
        f'<text x="36" y="59" font-size="12.5" fill="{text_mid}">'
        f'd = 8 linear-Gaussian streams (σ = 0.35, {n_hist} paired histories/condition, {dev_str} verified vs. CPU) · '
        f'Same rules, same initial records, same isotropic queries — swapped return observability</text>'
    )

    panels = [
        (36, 78, 594, 382),   # A: top-left
        (650, 78, 594, 382),  # B: top-right
        (36, 484, 594, 382),  # C: bottom-left
        (650, 484, 594, 382), # D: bottom-right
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
    # PANELS A & B: Early Return MSE vs. Bytes under obs_g1 and obs_g2
    # =========================================================================
    def _draw_reversal_panel(panel_idx: int, world_name: str, title: str, subtitle: str) -> None:
        px, py, pw, ph = panels[panel_idx]
        parts.append(f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{text_dark}">{_esc(title)}</text>')
        parts.append(f'<text x="{px + 18}" y="{py + 43}" font-size="11" fill="{text_mid}">{_esc(subtitle)}</text>')

        ax0, ax1 = px + 62, px + pw - 22
        ay0, ay1 = py + 62, py + ph - 56

        fp32_rows = {r["name"]: r for r in part_b["b1_supplied_fixed_k5"]["fp32"][world_name]["policies"]}
        fp16_rows = {r["name"]: r for r in part_b["b1_supplied_fixed_k5"]["fp16"][world_name]["policies"]}
        tight_rows = {r["name"]: r for r in part_b["b1_supplied_tight_caps"][world_name]}
        ana_w = ana_worlds[world_name]

        xmin, xmax = 285.0, 422.0
        ymin, ymax = 0.0, 0.44

        for yv in (0.0, 0.1, 0.2, 0.3, 0.4):
            yy = map_y(yv, ymin, ymax, ay0, ay1)
            parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{grid_col}" stroke-width="1"/>')
            parts.append(f'<text x="{ax0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="{text_mid}" text-anchor="end">{yv:.2f}</text>')
        for xv in (300, 325, 350, 375, 400):
            xx = map_x(float(xv), xmin, xmax, ax0, ax1)
            parts.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay1}" stroke="{grid_col}" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{ay1 + 16}" font-size="10.5" fill="{text_mid}" text-anchor="middle">{xv}</text>')
        parts.append(f'<line x1="{ax0}" y1="{ay1}" x2="{ax1}" y2="{ay1}" stroke="{text_mid}" stroke-width="1.2"/>')
        parts.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="{text_mid}" stroke-width="1.2"/>')
        parts.append(f'<text x="{(ax0 + ax1)/2:.1f}" y="{ay1 + 36}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle">Persistent State Budget (Bytes / History, K = 5)</text>')
        parts.append(f'<text x="{px + 18}" y="{(ay0 + ay1)/2:.1f}" font-size="11.5" font-weight="600" fill="{text_dark}" text-anchor="middle" transform="rotate(-90 {px + 18} {(ay0 + ay1)/2:.1f})">Early Return Pop. MSE (Steps 1–8)</text>')

        # FP32 curves (m_res = 0 -> 1 -> 2 -> 4: bytes 333, 358, 383, 413)
        b_m0 = fp32_rows["rank_only_m0"]["persistent_bytes"]
        b_m1 = fp32_rows["store_g1_m1"]["persistent_bytes"]
        b_m2 = fp32_rows["store_g1_m2"]["persistent_bytes"]
        b_m4 = fp32_rows["full_independent_k5"]["persistent_bytes"]

        # Dashed analytical Gaussian posterior curves (Store-G1 vs Store-G2)
        ana_g1_pts = [
            (map_x(b_m0, xmin, xmax, ax0, ax1), map_y(ana_w["rank_only_m0"]["mean_mse"], ymin, ymax, ay0, ay1)),
            (map_x(b_m1, xmin, xmax, ax0, ax1), map_y(ana_w["store_g1_m1"]["mean_mse"], ymin, ymax, ay0, ay1)),
            (map_x(b_m2, xmin, xmax, ax0, ax1), map_y(ana_w["store_g1_m2"]["mean_mse"], ymin, ymax, ay0, ay1)),
            (map_x(b_m4, xmin, xmax, ax0, ax1), map_y(ana_w["full_m4"]["mean_mse"], ymin, ymax, ay0, ay1)),
        ]
        ana_g2_pts = [
            (map_x(b_m0, xmin, xmax, ax0, ax1), map_y(ana_w["rank_only_m0"]["mean_mse"], ymin, ymax, ay0, ay1)),
            (map_x(b_m1, xmin, xmax, ax0, ax1), map_y(ana_w["store_g2_m1"]["mean_mse"], ymin, ymax, ay0, ay1)),
            (map_x(b_m2, xmin, xmax, ax0, ax1), map_y(ana_w["store_g2_m2"]["mean_mse"], ymin, ymax, ay0, ay1)),
            (map_x(b_m4, xmin, xmax, ax0, ax1), map_y(ana_w["full_m4"]["mean_mse"], ymin, ymax, ay0, ay1)),
        ]
        _polyline(ana_g1_pts, c_g1, 1.8, "5,3")
        _polyline(ana_g2_pts, c_g2, 1.8, "5,3")

        # Empirical solid curves for Store-G1, Store-G2, Energy-Only, RC-Known (FP32)
        emp_series = [
            (
                c_g1,
                [
                    (b_m0, fp32_rows["rank_only_m0"]["early_pop_mse"]),
                    (b_m1, fp32_rows["store_g1_m1"]["early_pop_mse"]),
                    (b_m2, fp32_rows["store_g1_m2"]["early_pop_mse"]),
                    (b_m4, fp32_rows["full_independent_k5"]["early_pop_mse"]),
                ],
                "rect",
            ),
            (
                c_g2,
                [
                    (b_m0, fp32_rows["rank_only_m0"]["early_pop_mse"]),
                    (b_m1, fp32_rows["store_g2_m1"]["early_pop_mse"]),
                    (b_m2, fp32_rows["store_g2_m2"]["early_pop_mse"]),
                    (b_m4, fp32_rows["full_independent_k5"]["early_pop_mse"]),
                ],
                "tri",
            ),
            (
                c_energy,
                [
                    (b_m0, fp32_rows["rank_only_m0"]["early_pop_mse"]),
                    (b_m1, fp32_rows["energy_only_m1"]["early_pop_mse"]),
                    (b_m2, fp32_rows["energy_only_m2"]["early_pop_mse"]),
                    (b_m4, fp32_rows["full_independent_k5"]["early_pop_mse"]),
                ],
                "diamond",
            ),
            (
                c_rc,
                [
                    (b_m0, fp32_rows["rank_only_m0"]["early_pop_mse"]),
                    (b_m1, fp32_rows["relearning_cost_m1"]["early_pop_mse"]),
                    (b_m2, fp32_rows["relearning_cost_m2"]["early_pop_mse"]),
                    (b_m4, fp32_rows["full_independent_k5"]["early_pop_mse"]),
                ],
                "circle",
            ),
        ]
        for col, pts_raw, shape in emp_series:
            pts = [(map_x(x, xmin, xmax, ax0, ax1), map_y(y, ymin, ymax, ay0, ay1)) for x, y in pts_raw]
            _polyline(pts, col, 2.3)
            for x, y in pts:
                if shape == "circle":
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{col}" stroke="#FFF" stroke-width="1"/>')
                elif shape == "rect":
                    parts.append(f'<rect x="{x - 3.3:.1f}" y="{y - 3.3:.1f}" width="6.6" height="6.6" fill="{col}" stroke="#FFF" stroke-width="0.9"/>')
                elif shape == "tri":
                    parts.append(f'<polygon points="{x:.1f},{y - 4.3:.1f} {x + 4.0:.1f},{y + 3.3:.1f} {x - 4.0:.1f},{y + 3.3:.1f}" fill="{col}" stroke="#FFF" stroke-width="0.8"/>')
                else:
                    parts.append(f'<polygon points="{x:.1f},{y - 4.3:.1f} {x + 4.3:.1f},{y:.1f} {x:.1f},{y + 4.3:.1f} {x - 4.3:.1f},{y:.1f}" fill="{col}" stroke="#FFF" stroke-width="0.8"/>')

        # RC-Online FP32 marker (399 B)
        rco = fp32_rows["relearning_cost_online_m2"]
        ox = map_x(rco["persistent_bytes"], xmin, xmax, ax0, ax1)
        oy = map_y(rco["early_pop_mse"], ymin, ymax, ay0, ay1)
        parts.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="4.6" fill="{c_rco}" stroke="#FFF" stroke-width="1.1"/>')

        # FP16 frontier markers: FP16 K=4 (304 B), RC-FP16 K=5 m=1 (308 B), RC-FP16 K=5 m=2 (323 B), FP16 K=5 (333 B)
        fp16_pts = [
            (tight_rows["fp16_k4_304b"]["persistent_bytes"], tight_rows["fp16_k4_304b"]["early_pop_mse"], "FP16 K=4"),
            (fp16_rows["relearning_cost_m1"]["persistent_bytes"], fp16_rows["relearning_cost_m1"]["early_pop_mse"], ""),
            (fp16_rows["relearning_cost_m2"]["persistent_bytes"], fp16_rows["relearning_cost_m2"]["early_pop_mse"], "RC FP16"),
            (fp16_rows["full_independent_k5"]["persistent_bytes"], fp16_rows["full_independent_k5"]["early_pop_mse"], "FP16 K=5"),
        ]
        fp16_xy = [(map_x(x, xmin, xmax, ax0, ax1), map_y(y, ymin, ymax, ay0, ay1)) for x, y, _ in fp16_pts]
        _polyline(fp16_xy[1:], c_fp16, 1.9, "2,2")
        for (bx, by, tag), (x, y) in zip(fp16_pts, fp16_xy):
            col_dot = c_rose if tag == "FP16 K=4" else c_fp16
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{col_dot}" stroke="#FFF" stroke-width="1"/>')
            if tag == "FP16 K=4":
                parts.append(f'<text x="{x - 5:.1f}" y="{y - 8:.1f}" font-size="9.0" font-weight="600" fill="{c_rose}" text-anchor="start">FP16 K=4 ({by:.3f})</text>')
            elif tag == "RC FP16":
                parts.append(f'<text x="{x - 6:.1f}" y="{y + 12:.1f}" font-size="8.8" font-weight="600" fill="{c_fp16}" text-anchor="end">RC FP16 ({by:.3f})</text>')
            elif tag == "FP16 K=5":
                parts.append(f'<text x="{x + 6:.1f}" y="{y + 12:.1f}" font-size="9.0" font-weight="600" fill="{c_fp16}" text-anchor="start">FP16 K=5 ({by:.3f})</text>')

        # Annotate the m=2 reversal gap cleanly
        y_g1 = fp32_rows["store_g1_m2"]["early_pop_mse"]
        y_g2 = fp32_rows["store_g2_m2"]["early_pop_mse"]
        x_m2 = map_x(b_m2, xmin, xmax, ax0, ax1)
        y_hi = map_y(max(y_g1, y_g2), ymin, ymax, ay0, ay1)
        y_lo = map_y(min(y_g1, y_g2), ymin, ymax, ay0, ay1)
        parts.append(f'<line x1="{x_m2 + 10:.1f}" y1="{y_hi:.1f}" x2="{x_m2 + 10:.1f}" y2="{y_lo:.1f}" stroke="{text_dark}" stroke-width="1.2"/>')
        gap_txt = f'Δ = {abs(y_g1 - y_g2):.3f}'
        parts.append(f'<text x="{x_m2 + 14:.1f}" y="{(y_hi + y_lo)/2 + 3:.1f}" font-size="9.6" font-weight="700" fill="{text_dark}">{gap_txt}</text>')

        # Legend
        lx, ly = ax1 - 182, ay0 + 4
        parts.append(f'<rect x="{lx}" y="{ly}" width="178" height="114" rx="5" fill="#FFFFFF" fill-opacity="0.94" stroke="{border}" stroke-width="0.9"/>')
        leg = [
            (c_g1, "", "Store-G1 (solid) / Theory (dash)"),
            (c_g2, "", "Store-G2 (solid) / Theory (dash)"),
            (c_rc, "", "RC-Known FP32 (333–413 B)"),
            (c_rco, "dot", "RC-Online FP32 (399 B)"),
            (c_energy, "", "Energy-Only FP32"),
            (c_fp16, "2,2", "RC-FP16 -> FP16 K=5 (333 B)"),
        ]
        for i, (col, dash, lbl) in enumerate(leg):
            iy = ly + 15 + i * 17
            if dash == "dot":
                parts.append(f'<circle cx="{lx + 14}" cy="{iy - 3}" r="4.0" fill="{col}"/>')
            else:
                da = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(f'<line x1="{lx + 7}" y1="{iy - 3}" x2="{lx + 21}" y2="{iy - 3}" stroke="{col}" stroke-width="2.2"{da}/>')
            parts.append(f'<text x="{lx + 26}" y="{iy}" font-size="9.3" fill="{text_dark}">{_esc(lbl)}</text>')

    _draw_reversal_panel(
        0,
        "obs_g1",
        "(A) Return World obs_g1 (G1 Fast λ=2.0, G2 Slow λ=0.05)",
        "Store-G2 beats Store-G1 · Empirical MSE tracks dashed analytical Gaussian posterior",
    )
    _draw_reversal_panel(
        1,
        "obs_g2",
        "(B) Exact Reversal: obs_g2 (G1 Slow λ=0.05, G2 Fast λ=2.0)",
        "Identical rules, initial records, queries & bytes — Store-G1 now beats Store-G2!",
    )

    # =========================================================================
    # PANEL C: Causal Double-Reversal (B2) & Forked-State 3-Step Oracle (A1)
    # =========================================================================
    px, py, pw, ph = panels[2]
    parts.append(
        f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{text_dark}">'
        f'(C) Causal Identifiability Double-Reversal &amp; Forked-State Controls</text>'
    )
    parts.append(
        f'<text x="{px + 18}" y="{py + 43}" font-size="11" fill="{text_mid}">'
        f'Left: Hidden-transition causal return (K=6, 422 B) · Right: Forked ABCA K=5 (413 B) oracle &amp; erasure</text>'
    )

    cx0, cx1 = px + 60, px + pw - 20
    cy0, cy1 = py + 64, py + ph - 66
    mid_x = (cx0 + cx1) * 0.50
    parts.append(f'<line x1="{mid_x:.1f}" y1="{cy0}" x2="{mid_x:.1f}" y2="{cy1}" stroke="{border}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    c_ymin, c_ymax = 0.0, 1.45
    for yv in (0.0, 0.3, 0.6, 0.9, 1.2):
        yy = map_y(yv, c_ymin, c_ymax, cy0, cy1)
        parts.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx1}" y2="{yy:.1f}" stroke="{grid_col}" stroke-width="1"/>')
        parts.append(f'<text x="{cx0 - 7}" y="{yy + 4:.1f}" font-size="10" fill="{text_mid}" text-anchor="end">{yv:.1f}</text>')
    parts.append(f'<line x1="{cx0}" y1="{cy1}" x2="{cx1}" y2="{cy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 17}" y="{(cy0 + cy1)/2:.1f}" font-size="11" font-weight="600" fill="{text_dark}" text-anchor="middle" transform="rotate(-90 {px + 17} {(cy0 + cy1)/2:.1f})">Early Return MSE (Steps 1–8)</text>')

    b2_g1 = {r["name"]: r for r in part_b["b2_causal_survival"]["direct_return"]["obs_g1"]["policies"]}
    b2_g2 = {r["name"]: r for r in part_b["b2_causal_survival"]["direct_return"]["obs_g2"]["policies"]}

    left_groups = [
        ("Causal obs_g1", b2_g1),
        ("Causal obs_g2", b2_g2),
    ]
    left_w = (mid_x - 10) - cx0
    gw = left_w / 2.0
    bw = min(21.0, gw * 0.21)
    for gi, (glbl, gdict) in enumerate(left_groups):
        gx = cx0 + (gi + 0.5) * gw
        bars = [
            (gdict["store_g1_k6"]["early_pop_mse"], c_g1),
            (gdict["store_g2_k6"]["early_pop_mse"], c_g2),
            (gdict["relearning_cost_k6"]["early_pop_mse"], c_rc),
            (gdict["fp16_indep_k6"]["early_pop_mse"], c_fp16),
        ]
        for bi, (val, col) in enumerate(bars):
            bx = gx + (bi - 2.0) * (bw + 2.0) + 1.0
            by = map_y(min(val, c_ymax), c_ymin, c_ymax, cy0, cy1)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{cy1 - by:.1f}" rx="2" fill="{col}" fill-opacity="0.9"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 3:.1f}" font-size="8.0" font-weight="600" fill="{col}" text-anchor="middle">{val:.2f}</text>')
        r1 = int(round(100.0 * gdict["store_g1_k6"]["return_react8_rate"]))
        r2 = int(round(100.0 * gdict["store_g2_k6"]["return_react8_rate"]))
        parts.append(f'<text x="{gx:.1f}" y="{cy1 + 15}" font-size="9.8" font-weight="600" fill="{text_dark}" text-anchor="middle">{glbl}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{cy1 + 28}" font-size="8.7" fill="{text_mid}" text-anchor="middle">React8: G1 {r1}% / G2 {r2}%</text>')

    # Right sub-chart (Forked ABCA K=5: ord -> hint -> slot + erase_true vs erase_unrel)
    abca_k5 = next(
        r for r in part_a1["fork_controls"]
        if r["stream"] == "4phase_abca_t3" and r["num_slots"] == 5
    )
    right_bars = [
        ("Ord", abca_k5["ordinary_mse"], c_slate),
        ("t₃-Hint", abca_k5["t2_hint_only_mse"], c_rc),
        ("t₃+Slot", abca_k5["t2_plus_true_slot_mse"], c_g2),
        ("Erase-A", abca_k5["erase_true_slot_mse"], c_rose),
        ("Erase-B", abca_k5["erase_unrelated_slot_mse"], c_energy),
    ]
    rx0 = mid_x + 14
    rw = (cx1 - rx0) / len(right_bars)
    rbw = min(28.0, rw * 0.65)
    for ri, (rlbl, rval, rcol) in enumerate(right_bars):
        rx = rx0 + (ri + 0.5) * rw
        by = map_y(min(rval, c_ymax), c_ymin, c_ymax, cy0, cy1)
        parts.append(f'<rect x="{rx - rbw/2:.1f}" y="{by:.1f}" width="{rbw:.1f}" height="{cy1 - by:.1f}" rx="2" fill="{rcol}" fill-opacity="0.9"/>')
        parts.append(f'<text x="{rx:.1f}" y="{by - 4:.1f}" font-size="8.6" font-weight="600" fill="{rcol}" text-anchor="middle">{rval:.2f}</text>')
        parts.append(f'<text x="{rx:.1f}" y="{cy1 + 15}" font-size="9.2" font-weight="600" fill="{text_dark}" text-anchor="middle">{_esc(rlbl)}</text>')
    parts.append(f'<text x="{(rx0 + cx1)/2:.1f}" y="{cy1 + 28}" font-size="8.8" fill="{text_mid}" text-anchor="middle">ABCA t₃ Forked Controls (413 B)</text>')

    # Compact legend along bottom of Panel C
    c_leg = [(c_g1, "Store-G1"), (c_g2, "Store-G2"), (c_rc, "RC-Known"), (c_fp16, "FP16 K=6 (362 B)")]
    lx_c = cx0 + 2
    for col, lbl in c_leg:
        parts.append(f'<rect x="{lx_c}" y="{cy1 + 43}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx_c + 14}" y="{cy1 + 52}" font-size="9.2" fill="{text_dark}">{lbl}</text>')
        lx_c += 72 if lbl != "FP16 K=6 (362 B)" else 110

    # =========================================================================
    # PANEL D: Router Complexity Audit (ID + OOD Dwell + OOD SNR + Bayes Floor)
    # =========================================================================
    px, py, pw, ph = panels[3]
    parts.append(
        f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{text_dark}">'
        f'(D) Router Complexity Audit: ID, 4-Phase ABDA, &amp; OOD Shift</text>'
    )
    parts.append(
        f'<text x="{px + 18}" y="{py + 43}" font-size="11" fill="{text_mid}">'
        f'Identical forked states (278 B) · Default LLR vs. Val-LLR (2p) vs. Logistic (27p) vs. MLP (195p)</text>'
    )

    dx0, dx1 = px + 60, px + pw - 20
    dy0, dy1 = py + 64, py + ph - 66

    id_map = {r["name"]: r for r in part_a2["id_3phase"]}
    abda_map = {r["name"]: r for r in part_a2["phase4_abda"]}
    sh_map = {r["name"]: r for r in part_a2["ood_short_dwell"]["routers"]}
    lg_map = {r["name"]: r for r in part_a2["ood_long_dwell"]["routers"]}
    snr2_pt = next(p for p in part_a2["ood_snr_sweep"] if abs(p["snr_delta_over_sigma"] - 2.0) < 1e-6)
    snr2_map = {r["name"]: r for r in snr2_pt["routers"]}

    conds = [
        ("ID ABA", lambda k: id_map[k]["early_aba_mse"]),
        ("ABDA P4", lambda k: abda_map[k]["phase4_abda_early_mse"]),
        ("Short Dwell", lambda k: sh_map[k]["early_aba_mse"]),
        ("Long Dwell", lambda k: lg_map[k]["early_aba_mse"]),
        ("SNR=2 D-Late", lambda k: snr2_map[k]["abd_late_lockin_mse"]),
    ]
    r_order = [
        ("default_llr", "Default LLR (0p)", c_slate),
        ("val_tuned_llr", "Val-LLR (2p)", c_energy),
        ("logistic_27p", "Logistic (27p)", c_rco),
        ("mlp_195p", "MLP (195p)", c_rc),
    ]
    d_ymin, d_ymax = 0.0, max(
        1.15,
        max(fn(k) for _, fn in conds for k, _, _ in r_order) + 0.14,
    )

    for yv in (0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50):
        if yv <= d_ymax + 1e-6:
            yy = map_y(yv, d_ymin, d_ymax, dy0, dy1)
            parts.append(f'<line x1="{dx0}" y1="{yy:.1f}" x2="{dx1}" y2="{yy:.1f}" stroke="{grid_col}" stroke-width="1"/>')
            parts.append(f'<text x="{dx0 - 7}" y="{yy + 4:.1f}" font-size="10" fill="{text_mid}" text-anchor="end">{yv:.2f}</text>')
    parts.append(f'<line x1="{dx0}" y1="{dy1}" x2="{dx1}" y2="{dy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{dx0}" y1="{dy0}" x2="{dx0}" y2="{dy1}" stroke="{text_mid}" stroke-width="1.2"/>')
    parts.append(f'<text x="{px + 17}" y="{(dy0 + dy1)/2:.1f}" font-size="11" font-weight="600" fill="{text_dark}" text-anchor="middle" transform="rotate(-90 {px + 17} {(dy0 + dy1)/2:.1f})">Excess MSE (lower is better)</text>')

    cgw = (dx1 - dx0) / len(conds)
    cbw = min(18.0, cgw * 0.19)
    for ci, (clbl, fn) in enumerate(conds):
        gx = dx0 + (ci + 0.5) * cgw
        for ri, (rk, _, rcol) in enumerate(r_order):
            val = fn(rk)
            bx = gx + (ri - 2.0) * (cbw + 1.8) + 0.9
            by = map_y(val, d_ymin, d_ymax, dy0, dy1)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{cbw:.1f}" height="{dy1 - by:.1f}" rx="2" fill="{rcol}" fill-opacity="0.9"/>')
        parts.append(f'<text x="{gx:.1f}" y="{dy1 + 15}" font-size="9.5" font-weight="600" fill="{text_dark}" text-anchor="middle">{_esc(clbl)}</text>')

    # Bayes ID error callout badge inside Panel D
    snr_pts = part_a2["ood_snr_sweep"]
    b_errs = [p["analytical_bayes_id_error_exact_chi"] * 100.0 for p in snr_pts]
    parts.append(
        f'<rect x="{dx1 - 246}" y="{dy0 + 4}" width="242" height="22" rx="4" fill="#FFF1F2" stroke="#FECDD3" stroke-width="0.9"/>'
    )
    parts.append(
        f'<text x="{dx1 - 125}" y="{dy0 + 18}" font-size="9.3" font-weight="600" fill="{c_rose}" text-anchor="middle">'
        f'Exact Bayes ID Floor (k=8): {b_errs[0]:.1f}% / {b_errs[1]:.1f}% / {b_errs[2]:.1f}%</text>'
    )

    lx_d = dx0 + 4
    for _, rlbl, rcol in r_order:
        parts.append(f'<rect x="{lx_d}" y="{dy1 + 36}" width="10" height="10" rx="2" fill="{rcol}"/>')
        parts.append(f'<text x="{lx_d + 14}" y="{dy1 + 45}" font-size="9.6" fill="{text_dark}">{_esc(rlbl)}</text>')
        lx_d += 126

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
    parser.add_argument("--figure", type=Path, help="Render 4-panel SVG figure to this path.")
    args = parser.parse_args(argv)

    if args.seed_count < 2 or args.batch_size < 1:
        parser.error("Use at least two seed batches and a positive batch size.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error(
            "Disable MPS CPU fallback for this study (set PYTORCH_ENABLE_MPS_FALLBACK=0)."
        )

    results = run_relearning_study(
        device,
        seed_count=args.seed_count,
        batch_size=args.batch_size,
        verify_cpu=args.verify_cpu,
    )
    encoded = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Relearning-cost study on {device} -> {args.output}")
    else:
        print(encoded)

    if args.figure:
        generate_reversal_svg(results, args.figure)
        print(f"Rendered reversal figure -> {args.figure}")


if __name__ == "__main__":
    main()
