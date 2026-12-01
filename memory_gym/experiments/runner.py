"""Deterministic, multi-seed empirical experiment runner for MemoryGym v2.

Implements:
- Phase 02: Mathematical theory verification (`run_phase02_theory`, 6/6 checks)
- Phase 03A: Audited Track 1 Ideal-KV sweeps (`run_phase03_track1`):
    * m1_capacity (exposing scale-invariant MI vs. uncalibrated R(D))
    * m1_shannon_cliff (true discrete exact-entropy B/H(X) cliff with real quantization)
    * m1_correlation (including Online Ridge & Decoupled Erase-Write)
    * m5_editing (including Decoupled Erase-Write)
    * m3_compression (honest autoregressive context keys + future extrapolation)
    * m2_completion
    * m7_temporal (including Multi-Timescale SSM)
    * m6_compositional (1-hop vs. 2-hop iterative multi-hop retrieval)
- Phase 03B: Audited Track 2 Learned End-to-End comparison (`run_phase03_track2`):
    * Strictly matched ACTIVE (gradient-receiving) parameters via `build_matched_e2e_model`
    * m1_e2e, m5_e2e (position-blind), and m5_e2e_timestamped (+t/T control)
- Phase 04: Audited Structural + Episodic suite (`run_phase04_structural_episodic`):
    * exception_sweep, world_comparison, pareto_m1, pareto_m4 (with unbiased NLMS baselines)
    * ablation_m4 (6-way marginal ablation matrix)
- Phase 05: Frontier Synthesis (`run_phase05_frontier`):
    * nonlinear_worlds (TTT-MLP + Episodic, Sparse Memory-MoE, baselines)
    * m8_rule_shift (non-stationary linear & polynomial rule shifts)
    * amortized_compute (O(T) explicit vs. O(1) compiled query FLOPs across T=16..256)
    * information_bottleneck (I(H; M) vs. I(M; Y) plane on affine & nonlinear worlds)
"""

from __future__ import annotations

import math
import platform
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from memory_gym.core import Episode, MemoryCost, MemoryOperator
from memory_gym.device import (
    get_device_info,
    resolve_device,
    seed_everything,
    synchronize,
)
from memory_gym.operators import (
    build_matched_e2e_model,
    build_operator,
    run_all_theory_checks,
)
from memory_gym.tasks import (
    compute_pareto_frontier,
    evaluate_episode,
    generate_m1_associative,
    generate_m1_shannon_cliff,
    generate_m2_pattern_completion,
    generate_m3_compression,
    generate_m4_latent_world,
    generate_m5_memory_editing,
    generate_m6_compositional,
    generate_m7_temporal,
    generate_m8_rule_shift,
)

DEFAULT_TRACK1_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_TRACK2_SEEDS: Tuple[int, ...] = (0, 1, 2)
QUICK_TRACK1_SEEDS: Tuple[int, ...] = (0, 1)
QUICK_TRACK2_SEEDS: Tuple[int, ...] = (0, 1)

# Sharp selectivity beta for unit-norm ideal-KV retrieval in Track 1.
IDEAL_KV_BETA: float = 10.0


def _build_track1_operator(
    name: str,
    key_dim: int,
    value_dim: int,
    *,
    beta: float = IDEAL_KV_BETA,
    max_slots: int = 16,
    episodic_slots: int = 8,
    decay: float = 0.95,
    use_bias: bool = False,
    forgetting_factor: float = 0.88,
    bits_per_float: int = 32,
) -> MemoryOperator:
    """Construct a Track 1 memory operator (including ablation & Phase 05 variants)."""
    op_name = name.strip().lower()
    if op_name == "softmax_attention":
        return build_operator(
            "softmax_attention", key_dim, value_dim, beta=beta, bits_per_float=bits_per_float
        )
    if op_name == "softmax_bounded":
        return build_operator(
            "softmax_bounded",
            key_dim,
            value_dim,
            beta=beta,
            max_slots=max_slots,
            bits_per_float=bits_per_float,
        )
    if op_name == "tied_kv_attention":
        return build_operator(
            "tied_kv_attention",
            key_dim,
            value_dim,
            beta=beta,
            mode="softmax",
            bits_per_float=bits_per_float,
        )
    if op_name == "linear_attention":
        return build_operator(
            "linear_attention",
            key_dim,
            value_dim,
            eta=1.0,
            normalize_keys=False,
            use_bias=use_bias,
            bits_per_float=bits_per_float,
        )
    if op_name == "linear_bias":
        return build_operator(
            "linear_attention",
            key_dim,
            value_dim,
            eta=1.0,
            normalize_keys=False,
            use_bias=True,
            bits_per_float=bits_per_float,
        )
    if op_name == "delta_rule":
        return build_operator(
            "delta_rule",
            key_dim,
            value_dim,
            eta=1.0,
            normalize_keys=True,
            learnable_eta=False,
            use_bias=use_bias,
            bits_per_float=bits_per_float,
        )
    if op_name == "delta_bias":
        return build_operator(
            "delta_rule",
            key_dim,
            value_dim,
            eta=1.0,
            normalize_keys=True,
            learnable_eta=False,
            use_bias=True,
            bits_per_float=bits_per_float,
        )
    if op_name == "gated_delta_rule":
        return build_operator(
            "gated_delta_rule",
            key_dim,
            value_dim,
            decay=decay,
            eta=1.0,
            normalize_keys=True,
            learnable=False,
            use_bias=use_bias,
            bits_per_float=bits_per_float,
        )
    if op_name == "structural_episodic":
        return build_operator(
            "structural_episodic",
            key_dim,
            value_dim,
            episodic_slots=episodic_slots,
            structural_mode="rls",
            bits_per_float=bits_per_float,
        )
    if op_name == "structural_episodic_delta":
        return build_operator(
            "structural_episodic_delta",
            key_dim,
            value_dim,
            episodic_slots=episodic_slots,
            bits_per_float=bits_per_float,
        )
    # Phase 04 ablation variants
    if op_name == "rls_only":
        return build_operator(
            "structural_episodic",
            key_dim,
            value_dim,
            episodic_slots=0,
            structural_mode="rls",
            use_bias=True,
            use_huber=True,
            use_drift_correction=True,
            use_retrieval_gate=True,
            bits_per_float=bits_per_float,
        )
    if op_name == "rls_slots_no_huber":
        return build_operator(
            "structural_episodic",
            key_dim,
            value_dim,
            episodic_slots=episodic_slots,
            structural_mode="rls",
            use_bias=True,
            use_huber=False,
            use_drift_correction=True,
            use_retrieval_gate=True,
            bits_per_float=bits_per_float,
        )
    if op_name == "rls_huber_no_drift":
        return build_operator(
            "structural_episodic",
            key_dim,
            value_dim,
            episodic_slots=episodic_slots,
            structural_mode="rls",
            use_bias=True,
            use_huber=True,
            use_drift_correction=False,
            use_retrieval_gate=True,
            bits_per_float=bits_per_float,
        )
    if op_name == "rls_no_gate":
        return build_operator(
            "structural_episodic",
            key_dim,
            value_dim,
            episodic_slots=episodic_slots,
            structural_mode="rls",
            use_bias=True,
            use_huber=True,
            use_drift_correction=True,
            use_retrieval_gate=False,
            bits_per_float=bits_per_float,
        )
    # Phase 05 frontier operators
    if op_name == "online_ridge_regression":
        return build_operator(
            "online_ridge_regression",
            key_dim,
            value_dim,
            rls_ridge=1e-2,
            forgetting_factor=1.0,
            use_bias=use_bias,
            bits_per_float=bits_per_float,
        )
    if op_name == "online_ridge_forgetting":
        return build_operator(
            "online_ridge_forgetting",
            key_dim,
            value_dim,
            rls_ridge=1e-2,
            forgetting_factor=forgetting_factor,
            use_bias=use_bias,
            bits_per_float=bits_per_float,
        )
    if op_name == "decoupled_erase_write":
        return build_operator(
            "decoupled_erase_write",
            key_dim,
            value_dim,
            beta=1.0,
            eta=1.0,
            rls_ridge=1e-2,
            normalize_keys=True,
            learnable_erase=False,
            use_bias=use_bias,
            bits_per_float=bits_per_float,
        )
    if op_name == "multi_timescale_ssm":
        return build_operator(
            "multi_timescale_ssm",
            key_dim,
            value_dim,
            num_scales=4,
            min_decay=0.65,
            max_decay=0.995,
            normalize_keys=True,
            bits_per_float=bits_per_float,
        )
    if op_name == "ttt_nonlinear_episodic":
        return build_operator(
            "ttt_nonlinear_episodic",
            key_dim,
            value_dim,
            hidden_dim=24,
            episodic_slots=episodic_slots,
            ttt_steps=3,
            ttt_lr=0.08,
            replay_window=16,
            bits_per_float=bits_per_float,
        )
    if op_name == "sparse_memory_moe":
        return build_operator(
            "sparse_memory_moe",
            key_dim,
            value_dim,
            lookup_slots=episodic_slots,
            bits_per_float=bits_per_float,
        )
    raise ValueError(f"Unsupported Track 1 operator: {name!r}")


def _quantize_tensor_uniform(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Apply real per-tensor symmetric uniform quantization to `bits` precision."""
    if bits >= 32 or x.numel() == 0:
        return x
    if not torch.is_floating_point(x):
        return x
    qmax = float((1 << (bits - 1)) - 1)
    max_abs = x.abs().amax().clamp(min=1e-8)
    scale = max_abs / qmax
    return torch.round(x / scale).clamp(-qmax, qmax) * scale


def _quantize_state(state: Any, bits: int) -> Any:
    """Recursively quantize floating-point tensors in a memory state."""
    if bits >= 32:
        return state
    if isinstance(state, torch.Tensor):
        return _quantize_tensor_uniform(state, bits)
    if isinstance(state, dict):
        return {k: _quantize_state(v, bits) for k, v in state.items()}
    if isinstance(state, tuple):
        return tuple(_quantize_state(v, bits) for v in state)
    if isinstance(state, list):
        return [_quantize_state(v, bits) for v in state]
    return state


def _aggregate_metric_dicts(seed_metrics: List[Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Aggregate per-seed metric dictionaries into finite (mean, std) dictionaries."""
    if not seed_metrics:
        return {}, {}
    all_keys: List[str] = []
    seen = set()
    for d in seed_metrics:
        for k in d:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for k in all_keys:
        vals = [float(d[k]) for d in seed_metrics if k in d and math.isfinite(float(d[k]))]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        means[k] = float(arr.mean())
        stds[k] = float(arr.std(ddof=0))
    return means, stds


def _eval_operator_across_seeds(
    operator_name: str,
    episodes_by_seed: List[Episode],
    *,
    device: torch.device | str = "cpu",
    beta: float = IDEAL_KV_BETA,
    max_slots: int = 16,
    episodic_slots: int = 8,
    decay: float = 0.95,
    use_bias: bool = False,
    forgetting_factor: float = 0.88,
    bits_per_float: int = 32,
    quantize_state_bits: Optional[int] = None,
) -> Tuple[Dict[str, float], Dict[str, float], float, float]:
    """Run one Track 1 operator across pre-generated episodes for all seeds."""
    dev = torch.device(device) if isinstance(device, str) else device
    seed_results: List[Dict[str, float]] = []
    state_bytes_list: List[float] = []
    flops_list: List[float] = []

    with torch.no_grad():
        for ep in episodes_by_seed:
            ep_dev = ep.to(dev)
            op = _build_track1_operator(
                operator_name,
                key_dim=ep.metadata.key_dim,
                value_dim=ep.metadata.value_dim,
                beta=beta,
                max_slots=max_slots,
                episodic_slots=episodic_slots,
                decay=decay,
                use_bias=use_bias,
                forgetting_factor=forgetting_factor,
                bits_per_float=bits_per_float,
            ).to(dev)

            if quantize_state_bits is not None and quantize_state_bits < 32:
                state = op.write_sequence(ep_dev.write_keys, ep_dev.write_values)
                state = _quantize_state(state, quantize_state_bits)
                preds = op.retrieve_batch(state, ep_dev.query_keys)
                w_flops, r_flops = op.estimate_flops(ep_dev.num_writes, ep_dev.num_queries)
                cost = MemoryCost(
                    state_floats=op.state_floats(state, ep_dev.num_writes),
                    bits_per_float=bits_per_float,
                    write_flops=w_flops,
                    read_flops=r_flops,
                )
            else:
                preds, _, cost = op.run_episode(ep_dev.write_keys, ep_dev.write_values, ep_dev.query_keys)

            metrics = evaluate_episode(preds.to("cpu"), ep, cost)
            metrics["read_flops_per_query"] = float(cost.read_flops) / max(float(ep.num_queries), 1.0)
            seed_results.append(metrics)
            state_bytes_list.append(float(cost.state_bytes))
            flops_list.append(float(cost.total_flops))

    means, stds = _aggregate_metric_dicts(seed_results)
    mean_bytes = float(np.mean(state_bytes_list))
    mean_flops = float(np.mean(flops_list))
    return means, stds, mean_bytes, mean_flops


def _run_sweep(
    x_name: str,
    x_values: Sequence[Any],
    operators: Sequence[str],
    seeds: Sequence[int],
    episode_fn: Callable[[Any, int], Episode],
    *,
    device: torch.device | str = "cpu",
    beta: float = IDEAL_KV_BETA,
    max_slots: int = 16,
    episodic_slots: int = 8,
    decay: float = 0.95,
    use_bias: bool = False,
    forgetting_factor: float = 0.88,
    bits_per_float: int = 32,
) -> List[Dict[str, Any]]:
    """Evaluate a list of operators across a sweep of x_values and seeds."""
    rows: List[Dict[str, Any]] = []
    for x_val in x_values:
        episodes = [episode_fn(x_val, int(s)) for s in seeds]
        for op_name in operators:
            means, stds, mean_bytes, mean_flops = _eval_operator_across_seeds(
                op_name,
                episodes,
                device=device,
                beta=beta,
                max_slots=max_slots,
                episodic_slots=episodic_slots,
                decay=decay,
                use_bias=use_bias,
                forgetting_factor=forgetting_factor,
                bits_per_float=bits_per_float,
            )
            rows.append(
                {
                    "operator": op_name,
                    "x_value": x_val,
                    "x_name": x_name,
                    "metrics_mean": means,
                    "metrics_std": stds,
                    "state_bytes": mean_bytes,
                    "total_flops": mean_flops,
                }
            )
    return rows


# =============================================================================
# Phase 02: Theory Verification (6/6 checks)
# =============================================================================


def run_phase02_theory() -> List[Dict[str, Any]]:
    """Run all 6 mathematical theory verification checks from memory_gym.operators."""
    summary = run_all_theory_checks()
    checks: List[Dict[str, Any]] = []
    for chk in summary["checks"]:
        checks.append(
            {
                "name": str(chk["name"]),
                "passed": bool(chk["passed"]),
                "summary": str(chk["summary"]),
                "metrics": chk["metrics"],
            }
        )
    return checks


# =============================================================================
# Phase 03A: Track 1 Ideal-KV Audited Failure Boundary Sweeps
# =============================================================================


def _run_shannon_cliff_sweep(
    seeds: Sequence[int],
    batch_size: int,
    device: torch.device | str = "cpu",
    quick: bool = False,
) -> List[Dict[str, Any]]:
    """Probe the true Shannon capacity cliff B / H(X) in [0.25, 0.5, 1.0, 2.0, 4.0].

    Uses exact discrete quantized codewords (`generate_m1_shannon_cliff`, N=8,
    value_bits=32 => exact H(V|K) = 256 bits) and physically bottlenecked +
    real int8-quantized (`bits_per_float=8`) memory states so every operator's
    actual physical state bit budget B matches `ratio * H(X)` honestly.
    """
    ratios = [0.25, 0.5, 1.0, 2.0, 4.0] if not quick else [0.25, 1.0, 4.0]
    num_pairs = 8
    value_bits = 32  # exact H(X) = 256 bits (multi-byte coordinate PAM)
    bits_q = 8  # real 8-bit uniform quantization on stored state tensors

    # Exact physical configurations matching B <= ratio * 256 bits at bits_per_float=8:
    # - softmax_bounded (d_k=d_v=4 => 8 floats/slot = 64 bits/slot, and d=8 at r=4):
    #     0.25->(4,4,1)=64b, 0.5->(4,4,2)=128b, 1.0->(4,4,4)=256b, 2.0->(4,4,8)=512b, 4.0->(8,8,8)=1024b
    # - matrix memories (d_k * d_v * 8 bits):
    #     0.25->(4,2)=64b, 0.5->(4,4)=128b, 1.0->(8,4)=256b, 2.0->(8,8)=512b, 4.0->(16,8)=1024b
    # - online_ridge_regression (d_k*(d_v + d_k) * 8 bits):
    #     0.25->(2,2)=64b, 0.5->(3,2)=120b, 1.0->(4,4)=256b, 2.0->(6,4)=480b, 4.0->(8,8)=1024b
    softmax_cfg = {
        0.25: (4, 4, 1),
        0.5: (4, 4, 2),
        1.0: (4, 4, 4),
        2.0: (4, 4, 8),
        4.0: (8, 8, 8),
    }
    matrix_dims = {
        0.25: (4, 2),
        0.5: (4, 4),
        1.0: (8, 4),
        2.0: (8, 8),
        4.0: (16, 8),
    }
    ridge_dims = {
        0.25: (2, 2),
        0.5: (3, 2),
        1.0: (4, 4),
        2.0: (6, 4),
        4.0: (8, 8),
    }

    rows: List[Dict[str, Any]] = []
    for ratio in ratios:
        # 1. Softmax bounded
        sk, sv, slots = softmax_cfg[ratio]
        ep_kv = [
            generate_m1_shannon_cliff(
                batch_size=batch_size,
                num_pairs=num_pairs,
                key_dim=sk,
                value_dim=sv,
                value_bits=value_bits,
                seed=15000 + int(round(ratio * 100)) * 11 + int(s),
            )
            for s in seeds
        ]
        m, sd, sb, fl = _eval_operator_across_seeds(
            "softmax_bounded",
            ep_kv,
            device=device,
            max_slots=slots,
            bits_per_float=bits_q,
            quantize_state_bits=bits_q,
        )
        rows.append(
            {
                "operator": "softmax_bounded",
                "x_value": float(ratio),
                "x_name": "shannon_budget_ratio",
                "metrics_mean": m,
                "metrics_std": sd,
                "state_bytes": sb,
                "total_flops": fl,
            }
        )

        # 2. Fixed-state matrix memories (linear_attention, delta_rule, gated_delta_rule)
        mk, mv = matrix_dims[ratio]
        ep_mat = [
            generate_m1_shannon_cliff(
                batch_size=batch_size,
                num_pairs=num_pairs,
                key_dim=mk,
                value_dim=mv,
                value_bits=value_bits,
                seed=15000 + int(round(ratio * 100)) * 11 + int(s),
            )
            for s in seeds
        ]
        for op_name in ("linear_attention", "delta_rule", "gated_delta_rule"):
            m, sd, sb, fl = _eval_operator_across_seeds(
                op_name,
                ep_mat,
                device=device,
                bits_per_float=bits_q,
                quantize_state_bits=bits_q,
            )
            rows.append(
                {
                    "operator": op_name,
                    "x_value": float(ratio),
                    "x_name": "shannon_budget_ratio",
                    "metrics_mean": m,
                    "metrics_std": sd,
                    "state_bytes": sb,
                    "total_flops": fl,
                }
            )

        # 3. Online Ridge Regression (honest A + P float budget <= ratio * H)
        rk, rv = ridge_dims[ratio]
        ep_ridge = [
            generate_m1_shannon_cliff(
                batch_size=batch_size,
                num_pairs=num_pairs,
                key_dim=rk,
                value_dim=rv,
                value_bits=value_bits,
                seed=15000 + int(round(ratio * 100)) * 11 + int(s),
            )
            for s in seeds
        ]
        m, sd, sb, fl = _eval_operator_across_seeds(
            "online_ridge_regression",
            ep_ridge,
            device=device,
            use_bias=False,
            bits_per_float=bits_q,
            quantize_state_bits=bits_q,
        )
        rows.append(
            {
                "operator": "online_ridge_regression",
                "x_value": float(ratio),
                "x_name": "shannon_budget_ratio",
                "metrics_mean": m,
                "metrics_std": sd,
                "state_bytes": sb,
                "total_flops": fl,
            }
        )

    return rows


def _run_m6_compositional(
    seeds: Sequence[int],
    batch_size: int,
    device: torch.device | str = "cpu",
) -> List[Dict[str, Any]]:
    """Evaluate 1-hop vs. 2-hop iterative compositional recall (`hops=1` & `hops=2`)."""
    dev = torch.device(device) if isinstance(device, str) else device
    ops = [
        "softmax_attention",
        "linear_attention",
        "delta_rule",
        "online_ridge_regression",
        "sparse_memory_moe",
    ]
    episodes = [
        generate_m6_compositional(
            batch_size=batch_size,
            num_chains=6,
            key_dim=16,
            value_dim=16,
            seed=6500 + int(s),
        )
        for s in seeds
    ]

    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for op_name in ops:
            seed_results: List[Dict[str, float]] = []
            sb_list: List[float] = []
            fl_list: List[float] = []

            for ep in episodes:
                ep_dev = ep.to(dev)
                op = _build_track1_operator(
                    op_name,
                    key_dim=16,
                    value_dim=16,
                    beta=IDEAL_KV_BETA,
                    max_slots=16,
                ).to(dev)

                # Execute both 1-hop and 2-hop retrieval via run_episode(..., hops=1/2)
                preds_1hop, state, cost_1 = op.run_episode(
                    ep_dev.write_keys, ep_dev.write_values, ep_dev.query_keys, hops=1
                )
                preds_2hop, _, _ = op.run_episode(
                    ep_dev.write_keys, ep_dev.write_values, ep_dev.query_keys, hops=2
                )
                two_hop_mask = ep_dev.query_masks["two_hop"].unsqueeze(-1)
                combined_preds = torch.where(two_hop_mask, preds_2hop, preds_1hop)

                # Exact compute accounting: 1-hop queries read once, 2-hop queries read twice
                n_one = int(ep.query_masks["one_hop"][0].sum().item())
                n_two = int(ep.query_masks["two_hop"][0].sum().item())
                w_flops, r_flops = op.estimate_flops(ep_dev.num_writes, n_one + 2 * n_two)
                cost = MemoryCost(
                    state_floats=op.state_floats(state, ep_dev.num_writes),
                    bits_per_float=op.bits_per_float,
                    write_flops=w_flops,
                    read_flops=r_flops,
                )
                metrics = evaluate_episode(combined_preds.to("cpu"), ep, cost)
                seed_results.append(metrics)
                sb_list.append(float(cost.state_bytes))
                fl_list.append(float(cost.total_flops))

            means, stds = _aggregate_metric_dicts(seed_results)
            rows.append(
                {
                    "operator": op_name,
                    "x_value": "2hop_chains",
                    "x_name": "composition_task",
                    "metrics_mean": means,
                    "metrics_std": stds,
                    "state_bytes": float(np.mean(sb_list)),
                    "total_flops": float(np.mean(fl_list)),
                }
            )
    return rows


def run_phase03_track1(
    seeds: Sequence[int] = DEFAULT_TRACK1_SEEDS,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    quick: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run all 8 audited Track 1 (Ideal-KV) diagnostic sweeps across M1-M7."""
    if quick:
        seeds = QUICK_TRACK1_SEEDS if seeds == DEFAULT_TRACK1_SEEDS else seeds
        batch_size = min(batch_size, 4)

    # 1. M1 Capacity Sweep: N in [4, 8, 16, 32, 64, 128], d_k=d_v=16
    cap_ns = [4, 16, 32, 64] if quick else [4, 8, 16, 32, 64, 128]
    cap_ops = [
        "softmax_attention",
        "softmax_bounded",
        "tied_kv_attention",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
        "structural_episodic",
    ]
    m1_capacity = _run_sweep(
        x_name="num_pairs",
        x_values=cap_ns,
        operators=cap_ops,
        seeds=seeds,
        episode_fn=lambda n, s: generate_m1_associative(
            batch_size=batch_size,
            num_pairs=int(n),
            key_dim=16,
            value_dim=16,
            key_correlation=0.0,
            value_bits=32,
            discrete=False,
            seed=1000 + int(n) * 17 + s,
        ),
        device=device,
        max_slots=16,
        episodic_slots=8,
    )

    # 2. M1 True Shannon Cliff Sweep: B / H(X) in [0.25, 0.5, 1.0, 2.0, 4.0]
    m1_shannon_cliff = _run_shannon_cliff_sweep(
        seeds=seeds,
        batch_size=batch_size,
        device=device,
        quick=quick,
    )

    # 3. M1 Correlation Sweep: rho in [0.0, 0.25, 0.5, 0.75, 0.9], N=16, d=16
    corr_rhos = [0.0, 0.5, 0.9] if quick else [0.0, 0.25, 0.5, 0.75, 0.9]
    corr_ops = [
        "softmax_attention",
        "tied_kv_attention",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
        "online_ridge_regression",
        "decoupled_erase_write",
    ]
    m1_correlation = _run_sweep(
        x_name="key_correlation",
        x_values=corr_rhos,
        operators=corr_ops,
        seeds=seeds,
        episode_fn=lambda rho, s: generate_m1_associative(
            batch_size=batch_size,
            num_pairs=16,
            key_dim=16,
            value_dim=16,
            key_correlation=float(rho),
            value_bits=32,
            discrete=False,
            seed=2000 + int(round(float(rho) * 100)) * 13 + s,
        ),
        device=device,
    )

    # 4. M5 Memory Editing Sweep: num_edits in [1, 4, 8, 12] out of N=16, d=16
    edit_counts = [1, 8] if quick else [1, 4, 8, 12]
    edit_ops = [
        "softmax_attention",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
        "decoupled_erase_write",
        "structural_episodic",
    ]
    m5_editing = _run_sweep(
        x_name="num_edits",
        x_values=edit_counts,
        operators=edit_ops,
        seeds=seeds,
        episode_fn=lambda ne, s: generate_m5_memory_editing(
            batch_size=batch_size,
            num_keys=16,
            num_edits=int(ne),
            key_dim=16,
            value_dim=16,
            key_correlation=0.0,
            seed=3000 + int(ne) * 19 + s,
        ),
        device=device,
        episodic_slots=8,
    )

    # 5. M3 Honest Compression Regimes (autoregressive context-window keys + future extrapolation)
    regimes = ["periodic", "hierarchical", "markov", "uniform_random"]
    m3_ops = [
        "softmax_attention",
        "softmax_bounded",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
        "online_ridge_regression",
        "structural_episodic",
    ]
    regime_seed_offset = {r: idx * 31 for idx, r in enumerate(regimes)}
    m3_compression = _run_sweep(
        x_name="regime",
        x_values=regimes,
        operators=m3_ops,
        seeds=seeds,
        episode_fn=lambda reg, s: generate_m3_compression(
            batch_size=batch_size,
            seq_len=32,
            key_dim=16,
            value_dim=16,
            regime=str(reg),
            vocab_size=8,
            period=4,
            markov_stay_prob=0.85,
            include_future_extrap=True,
            extrap_steps=8,
            context_window=4,
            seed=4000 + regime_seed_offset[str(reg)] + s,
        ),
        device=device,
        max_slots=16,
        episodic_slots=8,
    )

    # 6. M2 Pattern Completion: noise_std in [0.0, 0.15, 0.35, 0.6]
    noise_levels = [0.0, 0.35] if quick else [0.0, 0.15, 0.35, 0.6]
    m2_ops = [
        "tied_kv_attention",
        "softmax_attention",
        "linear_attention",
        "delta_rule",
    ]
    m2_completion = _run_sweep(
        x_name="noise_std",
        x_values=noise_levels,
        operators=m2_ops,
        seeds=seeds,
        episode_fn=lambda ns, s: generate_m2_pattern_completion(
            batch_size=batch_size,
            num_patterns=12,
            dim=16,
            corruption_prob=0.25,
            noise_std=float(ns),
            seed=5000 + int(round(float(ns) * 100)) * 23 + s,
        ),
        device=device,
    )

    # 7. M7 Temporal Retention: num_targets=8, num_distractors in [0, 16, 48] (+ multi_timescale_ssm)
    distractor_counts = [0, 16] if quick else [0, 16, 48]
    m7_ops = [
        "softmax_attention",
        "softmax_bounded",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
        "multi_timescale_ssm",
    ]
    m7_temporal = _run_sweep(
        x_name="num_distractors",
        x_values=distractor_counts,
        operators=m7_ops,
        seeds=seeds,
        episode_fn=lambda nd, s: generate_m7_temporal(
            batch_size=batch_size,
            num_targets=8,
            num_distractors=int(nd),
            key_dim=16,
            value_dim=16,
            seed=6000 + int(nd) * 29 + s,
        ),
        device=device,
        max_slots=16,
    )

    # 8. M6 Compositional Multi-Hop Recall (1-hop vs 2-hop)
    m6_compositional = _run_m6_compositional(
        seeds=seeds,
        batch_size=batch_size,
        device=device,
    )

    return {
        "m1_capacity": m1_capacity,
        "m1_shannon_cliff": m1_shannon_cliff,
        "m1_correlation": m1_correlation,
        "m5_editing": m5_editing,
        "m3_compression": m3_compression,
        "m2_completion": m2_completion,
        "m7_temporal": m7_temporal,
        "m6_compositional": m6_compositional,
    }


# =============================================================================
# Phase 03B: Track 2 Learned End-to-End Audited Comparison
# =============================================================================


def _build_track2_operator(name: str, dim: int) -> MemoryOperator:
    """Build operator for Track 2 EndToEndMemoryModel training."""
    op_name = name.strip().lower()
    if op_name == "softmax_attention":
        return build_operator("softmax_attention", dim, dim, beta=float(dim) ** -0.5)
    if op_name == "tied_kv_attention":
        return build_operator("tied_kv_attention", dim, dim, beta=float(dim) ** -0.5, mode="softmax")
    if op_name == "linear_attention":
        return build_operator("linear_attention", dim, dim, eta=1.0 / math.sqrt(dim), normalize_keys=True)
    if op_name == "delta_rule":
        return build_operator("delta_rule", dim, dim, eta=1.0, normalize_keys=True, learnable_eta=False)
    if op_name == "gated_delta_rule":
        return build_operator(
            "gated_delta_rule",
            dim,
            dim,
            decay=0.95,
            eta=1.0,
            normalize_keys=True,
            learnable=False,
        )
    if op_name == "decoupled_erase_write":
        return build_operator(
            "decoupled_erase_write",
            dim,
            dim,
            beta=1.0,
            eta=1.0,
            rls_ridge=1.0,
            normalize_keys=True,
            learnable_erase=True,
        )
    raise ValueError(f"Unsupported Track 2 operator: {name!r}")


def _train_and_eval_track2_task(
    task_name: str,
    operators: Sequence[str],
    seeds: Sequence[int],
    episode_factory: Callable[[int, int], Episode],
    *,
    input_dim: int,
    dim: int = 12,
    base_hidden_dim: int = 32,
    train_steps: int = 200,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    lr: float = 4e-3,
    seed_base: int = 70000,
    device: torch.device | str = "cpu",
) -> List[Dict[str, Any]]:
    """Train active-parameter-matched EndToEndMemoryModels and compare vs. Track 1."""
    dev = torch.device(device) if isinstance(device, str) else device
    rows: List[Dict[str, Any]] = []

    eval_episodes = [episode_factory(eval_batch_size, seed_base + 9000 + int(s)) for s in seeds]

    # Reference active parameter budget from a decoupled model at base_hidden_dim
    ref_op = _build_track2_operator("softmax_attention", dim=dim)
    ref_model = build_matched_e2e_model(
        input_dim=input_dim,
        output_dim=dim,
        memory_operator=ref_op,
        base_hidden_dim=base_hidden_dim,
    )
    target_active = ref_model.count_active_parameters()

    for op_name in operators:
        t1_means, _, _, _ = _eval_operator_across_seeds(op_name, eval_episodes, device=dev)

        t2_seed_metrics: List[Dict[str, float]] = []
        param_count: Optional[int] = None
        active_param_count: Optional[int] = None
        hidden_dim_used: Optional[int] = None
        state_bytes_list: List[float] = []

        for idx, s in enumerate(seeds):
            seed_everything(seed_base + int(s) * 1009, dev)
            mem_op = _build_track2_operator(op_name, dim=dim)
            model = build_matched_e2e_model(
                input_dim=input_dim,
                output_dim=dim,
                memory_operator=mem_op,
                target_active_params=target_active,
                base_hidden_dim=base_hidden_dim,
            ).to(dev)

            if param_count is None:
                param_count = model.count_parameters()
                active_param_count = model.count_active_parameters()
                hidden_dim_used = model.hidden_dim

            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            model.train()
            for step in range(train_steps):
                ep_train = episode_factory(batch_size, seed_base + int(s) * 10000 + step).to(dev)
                optimizer.zero_grad(set_to_none=True)
                preds, _ = model(ep_train)
                loss = F.mse_loss(preds, ep_train.query_targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            model.eval()
            with torch.no_grad():
                ep_eval = eval_episodes[idx]
                eval_preds, cost = model(ep_eval.to(dev))
                metrics = evaluate_episode(eval_preds.to("cpu"), ep_eval, cost)
                t2_seed_metrics.append(metrics)
                state_bytes_list.append(float(cost.state_bytes))

        t2_mean, t2_std = _aggregate_metric_dicts(t2_seed_metrics)
        rows.append(
            {
                "operator": op_name,
                "task": task_name,
                "param_count": int(param_count or 0),
                "active_param_count": int(active_param_count or 0),
                "hidden_dim": int(hidden_dim_used or base_hidden_dim),
                "train_steps": int(train_steps),
                "track1_ref": t1_means,
                "track2_mean": t2_mean,
                "track2_std": t2_std,
                "state_bytes": float(np.mean(state_bytes_list)),
            }
        )

    # Verify active parameter counts are genuinely matched within 3% across all operators
    actives = [r["active_param_count"] for r in rows]
    max_rel_diff = (max(actives) - min(actives)) / max(min(actives), 1)
    if max_rel_diff > 0.03:
        raise RuntimeError(
            f"Track 2 active parameter counts diverged by {max_rel_diff:.2%} in {task_name}: "
            f"{[(r['operator'], r['active_param_count']) for r in rows]}"
        )

    return rows


def run_phase03_track2(
    seeds: Sequence[int] = DEFAULT_TRACK2_SEEDS,
    train_steps: int = 200,
    dim: int = 12,
    batch_size: int = 16,
    device: torch.device | str = "cpu",
    quick: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run Track 2 End-to-End comparison on M1, M5 (position-blind), and M5 (timestamped)."""
    if quick:
        seeds = QUICK_TRACK2_SEEDS if seeds == DEFAULT_TRACK2_SEEDS else seeds
        train_steps = min(train_steps, 25)
        batch_size = min(batch_size, 8)

    m1_ops = [
        "softmax_attention",
        "tied_kv_attention",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
    ]
    m5_ops = [
        "softmax_attention",
        "tied_kv_attention",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
        "decoupled_erase_write",
    ]

    m1_e2e = _train_and_eval_track2_task(
        task_name="M1_associative",
        operators=m1_ops,
        seeds=seeds,
        episode_factory=lambda bs, s: generate_m1_associative(
            batch_size=bs,
            num_pairs=8,
            key_dim=dim,
            value_dim=dim,
            key_correlation=0.0,
            value_bits=32,
            discrete=False,
            seed=s,
        ),
        input_dim=2 * dim,
        dim=dim,
        base_hidden_dim=32,
        train_steps=train_steps,
        batch_size=batch_size,
        eval_batch_size=16 if quick else 32,
        lr=4e-3,
        seed_base=70000,
        device=device,
    )

    m5_e2e = _train_and_eval_track2_task(
        task_name="M5_memory_editing",
        operators=m5_ops,
        seeds=seeds,
        episode_factory=lambda bs, s: generate_m5_memory_editing(
            batch_size=bs,
            num_keys=8,
            num_edits=3,
            key_dim=dim,
            value_dim=dim,
            key_correlation=0.0,
            include_timestamps=False,
            seed=s,
        ),
        input_dim=2 * dim,
        dim=dim,
        base_hidden_dim=32,
        train_steps=train_steps,
        batch_size=batch_size,
        eval_batch_size=16 if quick else 32,
        lr=4e-3,
        seed_base=80000,
        device=device,
    )

    m5_e2e_timestamped = _train_and_eval_track2_task(
        task_name="M5_memory_editing_timestamped",
        operators=m5_ops,
        seeds=seeds,
        episode_factory=lambda bs, s: generate_m5_memory_editing(
            batch_size=bs,
            num_keys=8,
            num_edits=3,
            key_dim=dim,
            value_dim=dim,
            key_correlation=0.0,
            include_timestamps=True,
            seed=s,
        ),
        input_dim=2 * dim + 1,
        dim=dim,
        base_hidden_dim=32,
        train_steps=train_steps,
        batch_size=batch_size,
        eval_batch_size=16 if quick else 32,
        lr=4e-3,
        seed_base=85000,
        device=device,
    )

    return {
        "m1_e2e": m1_e2e,
        "m5_e2e": m5_e2e,
        "m5_e2e_timestamped": m5_e2e_timestamped,
    }


# =============================================================================
# Phase 04: Structural + Episodic Hypothesis, 6-Way Ablation & Pareto Frontier
# =============================================================================


def run_phase04_structural_episodic(
    seeds: Sequence[int] = DEFAULT_TRACK1_SEEDS,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    quick: bool = False,
    m1_capacity_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate Structural + Episodic decomposition, 6-way ablation & Pareto frontiers."""
    if quick:
        seeds = QUICK_TRACK1_SEEDS if seeds == DEFAULT_TRACK1_SEEDS else seeds
        batch_size = min(batch_size, 4)

    p4_ops = [
        "structural_episodic",
        "structural_episodic_delta",
        "softmax_attention",
        "softmax_bounded",
        "linear_attention",
        "delta_rule",
        "gated_delta_rule",
    ]

    # Sweep 1: M4 linear_with_exceptions across exception_frac in [0.0, 0.1, 0.25, 0.5]
    exc_fracs = [0.0, 0.25, 0.5] if quick else [0.0, 0.1, 0.25, 0.5]
    exception_sweep = _run_sweep(
        x_name="exception_frac",
        x_values=exc_fracs,
        operators=p4_ops,
        seeds=seeds,
        episode_fn=lambda ef, s: generate_m4_latent_world(
            batch_size=batch_size,
            num_train=32,
            num_test_id=12,
            num_test_ood=12,
            key_dim=8,
            value_dim=8,
            world="linear_with_exceptions",
            noise_std=0.0,
            exception_frac=float(ef),
            seed=9000 + int(round(float(ef) * 100)) * 37 + s,
        ),
        device=device,
        beta=8.0,
        max_slots=16,
        episodic_slots=8,
    )

    # Sweep 2: World Complexity Comparison
    worlds = ["linear", "low_rank", "polynomial", "periodic"]
    world_seed_offset = {w: idx * 41 for idx, w in enumerate(worlds)}
    world_comparison = _run_sweep(
        x_name="world",
        x_values=worlds,
        operators=p4_ops,
        seeds=seeds,
        episode_fn=lambda w, s: generate_m4_latent_world(
            batch_size=batch_size,
            num_train=32,
            num_test_id=12,
            num_test_ood=12,
            key_dim=8,
            value_dim=8,
            world=str(w),
            noise_std=0.0,
            exception_frac=0.0,
            seed=9500 + world_seed_offset[str(w)] + s,
        ),
        device=device,
        beta=8.0,
        max_slots=16,
        episodic_slots=8,
    )

    # 6-Way Ablation Matrix on M4 linear_with_exceptions (exception_frac=0.25)
    ablation_ops = [
        "linear_bias",
        "delta_bias",
        "rls_only",
        "rls_slots_no_huber",
        "rls_huber_no_drift",
        "structural_episodic",
    ]
    ablation_episodes = [
        generate_m4_latent_world(
            batch_size=batch_size,
            num_train=32,
            num_test_id=12,
            num_test_ood=12,
            key_dim=8,
            value_dim=8,
            world="linear_with_exceptions",
            noise_std=0.0,
            exception_frac=0.25,
            seed=9000 + 25 * 37 + int(s),
        )
        for s in seeds
    ]
    ablation_m4: List[Dict[str, Any]] = []
    for op_name in ablation_ops:
        means, stds, mean_bytes, mean_flops = _eval_operator_across_seeds(
            op_name,
            ablation_episodes,
            device=device,
            beta=8.0,
            max_slots=16,
            episodic_slots=8,
        )
        ablation_m4.append(
            {
                "operator": op_name,
                "x_value": 0.25,
                "x_name": "exception_frac",
                "metrics_mean": means,
                "metrics_std": stds,
                "state_bytes": mean_bytes,
                "total_flops": mean_flops,
            }
        )

    # Pareto Frontier 1: M1 Capacity at N=32, d=16 (Min State Bytes vs. Max Recoverable Bits)
    if m1_capacity_rows is not None:
        n32_rows = [r for r in m1_capacity_rows if int(r["x_value"]) == 32]
    else:
        n32_rows = _run_sweep(
            x_name="num_pairs",
            x_values=[32],
            operators=[
                "softmax_attention",
                "softmax_bounded",
                "tied_kv_attention",
                "linear_attention",
                "delta_rule",
                "gated_delta_rule",
                "structural_episodic",
            ],
            seeds=seeds,
            episode_fn=lambda n, s: generate_m1_associative(
                batch_size=batch_size,
                num_pairs=int(n),
                key_dim=16,
                value_dim=16,
                key_correlation=0.0,
                value_bits=32,
                discrete=False,
                seed=1000 + int(n) * 17 + s,
            ),
            device=device,
            max_slots=16,
            episodic_slots=8,
        )

    if not any(r["operator"] == "structural_episodic_delta" for r in n32_rows):
        se_delta_n32 = _run_sweep(
            x_name="num_pairs",
            x_values=[32],
            operators=["structural_episodic_delta"],
            seeds=seeds,
            episode_fn=lambda n, s: generate_m1_associative(
                batch_size=batch_size,
                num_pairs=int(n),
                key_dim=16,
                value_dim=16,
                key_correlation=0.0,
                value_bits=32,
                discrete=False,
                seed=1000 + int(n) * 17 + s,
            ),
            device=device,
            max_slots=16,
            episodic_slots=8,
        )
        n32_rows = list(n32_rows) + se_delta_n32

    pareto_m1_points: List[Dict[str, Any]] = []
    for r in n32_rows:
        m = r["metrics_mean"]
        pareto_m1_points.append(
            {
                "operator": r["operator"],
                "state_bytes": float(r["state_bytes"]),
                "recoverable_bits": float(m.get("recoverable_bits", 0.0)),
                "recoverable_bits_rd": float(m.get("recoverable_bits_rd", 0.0)),
                "recoverable_bits_mi": float(m.get("recoverable_bits_mi", 0.0)),
                "recall_acc": float(m.get("recall_acc", 0.0)),
                "mse": float(m.get("mse", 0.0)),
                "eta_memory": float(m.get("eta_memory", 0.0)),
                "total_flops": float(r["total_flops"]),
            }
        )
    pareto_m1_frontier = compute_pareto_frontier(
        pareto_m1_points,
        x_key="state_bytes",
        y_key="recoverable_bits",
        minimize_x=True,
        maximize_y=True,
    )

    # Pareto Frontier 2: M4 linear_with_exceptions at exception_frac=0.25
    pareto_m4_points: List[Dict[str, Any]] = []
    exc25_rows = [r for r in exception_sweep if abs(float(r["x_value"]) - 0.25) < 1e-6]
    # Also include fair delta_bias on M4 Pareto frontier
    delta_bias_row = next((r for r in ablation_m4 if r["operator"] == "delta_bias"), None)
    if delta_bias_row is not None:
        exc25_rows = list(exc25_rows) + [delta_bias_row]

    for r in exc25_rows:
        m = r["metrics_mean"]
        pareto_m4_points.append(
            {
                "operator": r["operator"],
                "state_bytes": float(r["state_bytes"]),
                "unseen_ood_mse": float(m.get("unseen_ood_mse", m.get("mse", 0.0))),
                "unseen_id_mse": float(m.get("unseen_id_mse", m.get("mse", 0.0))),
                "seen_structural_mse": float(m.get("seen_structural_mse", m.get("mse", 0.0))),
                "seen_exception_mse": float(m.get("seen_exception_mse", m.get("mse", 0.0))),
                "recoverable_bits": float(m.get("recoverable_bits", 0.0)),
                "eta_memory": float(m.get("eta_memory", 0.0)),
                "total_flops": float(r["total_flops"]),
            }
        )
    pareto_m4_frontier = compute_pareto_frontier(
        pareto_m4_points,
        x_key="state_bytes",
        y_key="unseen_ood_mse",
        minimize_x=True,
        maximize_y=False,
    )

    return {
        "exception_sweep": exception_sweep,
        "world_comparison": world_comparison,
        "ablation_m4": ablation_m4,
        "pareto_m1": {
            "points": pareto_m1_points,
            "frontier": pareto_m1_frontier,
        },
        "pareto_m4": {
            "points": pareto_m4_points,
            "frontier": pareto_m4_frontier,
        },
    }


# =============================================================================
# Phase 05: Frontier Synthesis (Nonlinear, M8 Rule Shift, Amortized FLOPs, IB)
# =============================================================================


def run_phase05_frontier(
    seeds: Sequence[int] = DEFAULT_TRACK1_SEEDS,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    quick: bool = False,
) -> Dict[str, Any]:
    """Run Phase 05 frontier benchmarks across nonlinear worlds, M8 rule shifts,
    amortized query-compute scaling, and the Information Bottleneck plane."""
    if quick:
        seeds = QUICK_TRACK1_SEEDS if seeds == DEFAULT_TRACK1_SEEDS else seeds
        batch_size = min(batch_size, 4)

    # 1. Nonlinear Worlds + Exceptions: TTT-MLP+Episodic & Sparse Memory-MoE vs baselines
    nl_worlds = ["polynomial", "periodic", "linear_with_exceptions"]
    nl_ops = [
        "ttt_nonlinear_episodic",
        "sparse_memory_moe",
        "structural_episodic",
        "online_ridge_regression",
        "softmax_attention",
        "delta_bias",
    ]
    nl_seed_offset = {"polynomial": 100, "periodic": 200, "linear_with_exceptions": 300}
    nonlinear_worlds = _run_sweep(
        x_name="world",
        x_values=nl_worlds,
        operators=nl_ops,
        seeds=seeds,
        episode_fn=lambda w, s: generate_m4_latent_world(
            batch_size=batch_size,
            num_train=32,
            num_test_id=12,
            num_test_ood=12,
            key_dim=8,
            value_dim=8,
            world=str(w),
            noise_std=0.0,
            exception_frac=0.25 if str(w) == "linear_with_exceptions" else 0.0,
            seed=11000 + nl_seed_offset[str(w)] + s,
        ),
        device=device,
        beta=8.0,
        max_slots=16,
        episodic_slots=8,
        use_bias=True,
    )

    # 2. M8 Non-Stationary Rule-Shift Plasticity (linear & polynomial mid-stream shifts)
    m8_worlds = ["linear", "polynomial"]
    m8_ops = [
        "online_ridge_forgetting",
        "ttt_nonlinear_episodic",
        "gated_delta_rule",
        "delta_bias",
        "softmax_attention",
        "softmax_bounded",
        "sparse_memory_moe",
    ]
    m8_seed_offset = {"linear": 100, "polynomial": 200}
    m8_rule_shift = _run_sweep(
        x_name="world",
        x_values=m8_worlds,
        operators=m8_ops,
        seeds=seeds,
        episode_fn=lambda w, s: generate_m8_rule_shift(
            batch_size=batch_size,
            num_phase1=24,
            num_phase2=24,
            num_test_id=12,
            num_test_ood=12,
            key_dim=8,
            value_dim=8,
            world=str(w),
            noise_std=0.0,
            seed=12000 + m8_seed_offset[str(w)] + s,
        ),
        device=device,
        beta=8.0,
        max_slots=24,
        episodic_slots=8,
        decay=0.90,
        use_bias=True,
        forgetting_factor=0.88,
    )

    # 3. Amortized Compute Scaling: Query-Time FLOPs/Query vs. History Length T
    amort_ts = [16, 64, 256] if quick else [16, 32, 64, 128, 256]
    amort_seeds = list(seeds[:2] if quick else seeds[:3])
    amort_bs = min(batch_size, 4)
    amort_ops = [
        "softmax_attention",
        "online_ridge_regression",
        "delta_bias",
        "structural_episodic",
        "ttt_nonlinear_episodic",
    ]
    amortized_compute = _run_sweep(
        x_name="history_length",
        x_values=amort_ts,
        operators=amort_ops,
        seeds=amort_seeds,
        episode_fn=lambda t_len, s: generate_m4_latent_world(
            batch_size=amort_bs,
            num_train=int(t_len),
            num_test_id=12,
            num_test_ood=12,
            key_dim=8,
            value_dim=8,
            world="linear",
            noise_std=0.0,
            exception_frac=0.0,
            seed=13000 + int(t_len) * 7 + s,
        ),
        device=device,
        beta=8.0,
        max_slots=16,
        episodic_slots=8,
        use_bias=True,
    )

    # Expose top-level read_flops_per_query convenience field on amortized_compute rows
    for row in amortized_compute:
        row["read_flops_per_query"] = float(row["metrics_mean"].get("read_flops_per_query", 0.0))

    # 4. Information Bottleneck Plane: (state_bits, I(H;M), I(M;Y), compression_ratio, OOD MSE)
    # Computed cleanly across both M4 linear_with_exceptions and M4 polynomial worlds
    ib_ops = [
        "softmax_attention",
        "softmax_bounded",
        "linear_bias",
        "delta_bias",
        "gated_delta_rule",
        "online_ridge_regression",
        "structural_episodic",
        "ttt_nonlinear_episodic",
        "sparse_memory_moe",
    ]
    information_bottleneck: List[Dict[str, Any]] = []
    for world_name, exc_frac in (("linear_with_exceptions", 0.25), ("polynomial", 0.0)):
        ib_eps = [
            generate_m4_latent_world(
                batch_size=batch_size,
                num_train=32,
                num_test_id=12,
                num_test_ood=12,
                key_dim=8,
                value_dim=8,
                world=world_name,
                noise_std=0.0,
                exception_frac=exc_frac,
                seed=14000 + (100 if world_name == "polynomial" else 0) + int(s),
            )
            for s in seeds
        ]
        for op_name in ib_ops:
            means, stds, mean_bytes, mean_flops = _eval_operator_across_seeds(
                op_name,
                ib_eps,
                device=device,
                beta=8.0,
                max_slots=16,
                episodic_slots=8,
                use_bias=True,
            )
            information_bottleneck.append(
                {
                    "operator": op_name,
                    "world": world_name,
                    "x_value": world_name,
                    "state_bits": float(means.get("state_bits", mean_bytes * 8.0)),
                    "state_bytes": float(mean_bytes),
                    "ib_history_bits": float(means.get("ib_history_bits", 0.0)),
                    "ib_predictive_bits": float(means.get("ib_predictive_bits", 0.0)),
                    "ib_compression_ratio": float(means.get("ib_compression_ratio", 0.0)),
                    "unseen_ood_mse": float(means.get("unseen_ood_mse", means.get("mse", 0.0))),
                    "metrics_mean": means,
                    "metrics_std": stds,
                    "total_flops": float(mean_flops),
                }
            )

    return {
        "nonlinear_worlds": nonlinear_worlds,
        "m8_rule_shift": m8_rule_shift,
        "amortized_compute": amortized_compute,
        "information_bottleneck": information_bottleneck,
    }


def run_full_suite(
    quick: bool = False,
    device: str | torch.device | None = "cpu",
) -> Dict[str, Any]:
    """Execute Phases 02, 03A, 03B, 04, and 05 and return the complete benchmark payload."""
    dev = resolve_device(device)
    dev_info = get_device_info(dev)

    synchronize(dev)
    t0 = time.perf_counter()

    track1_seeds = list(QUICK_TRACK1_SEEDS if quick else DEFAULT_TRACK1_SEEDS)
    track2_seeds = list(QUICK_TRACK2_SEEDS if quick else DEFAULT_TRACK2_SEEDS)

    phase02 = run_phase02_theory()
    phase03_t1 = run_phase03_track1(seeds=track1_seeds, device=dev, quick=quick)
    phase03_t2 = run_phase03_track2(seeds=track2_seeds, device=dev, quick=quick)
    phase04 = run_phase04_structural_episodic(
        seeds=track1_seeds,
        device=dev,
        quick=quick,
        m1_capacity_rows=phase03_t1["m1_capacity"],
    )
    phase05 = run_phase05_frontier(
        seeds=track1_seeds,
        device=dev,
        quick=quick,
    )

    synchronize(dev)
    elapsed = time.perf_counter() - t0
    return {
        "meta": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": str(dev),
            "device_info": dev_info,
            "seeds": track1_seeds,
            "track2_seeds": track2_seeds,
            "quick_mode": bool(quick),
            "runtime_seconds": round(float(elapsed), 3),
        },
        "phase02_theory": phase02,
        "phase03_track1": phase03_t1,
        "phase03_track2": phase03_t2,
        "phase04_structural_episodic": phase04,
        "phase05_frontier": phase05,
    }
