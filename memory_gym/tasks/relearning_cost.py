"""Deterministic procedural generators and analytical predictors for the
Relearning-Cost & Regime-Reactivation Extension Study.

Provides:
1. ``generate_abda_reactivation``: paired 4-phase streams
   (``abda``, ``abca``, ``cbda``, ``no_switch``) with randomized hidden
   transition times, exact Euclidean separation ``||theta_D - theta_A||_2 = delta``
   (with ``theta_D _|_ theta_B``), and evaluator-only integer lineage IDs
   (``0=A, 1=B, 2=C, 3=D, -1=pad``).
2. ``generate_relearning_reversal``: falsifiable relearning-cost reversal
   benchmark holding the exact same rules, initial isotropic stream records,
   and isotropic evaluation queries fixed while swapping ONLY the return-phase
   observation covariance between ``obs_g1`` (Group 1 fast, Group 2 slow) and
   ``obs_g2`` (Group 1 slow, Group 2 fast), plus paired cold controls, isotropic
   controls, and optional causal ``D -> A`` near-novel distractor streams.
3. Exact analytical predictors:
   - ``analytical_relearning_mse``: exact random-matrix Wishart posterior excess
     MSE + closed-form diagonal Gaussian lower bound + per-coordinate marginal
     relearning value ``Delta V_j(H)``.
   - ``analytical_marginal_relearning_value``: batched PyTorch (CPU & MPS FP32
     safe) coordinate relearning-value scorer for online residual allocators.
   - ``estimate_stored_variance``: exact Wishart posterior variance after
     ``n_init`` initial-phase observations.
   - ``analytical_bayes_id_error`` (plus ``exact_chi_bayes_id_error`` and
     ``fixed_norm_bayes_id_error``): exact Student-t_k Bayes identification
     error under random Gaussian design ``x_t ~ N(0, I_d)`` alongside the
     fixed-norm Gaussian approximation.

All generators construct a local CPU ``torch.Generator`` seeded with ``seed``
(zero global RNG mutation) and output FP32/INT64/BOOL tensors safe for both
CPU and Apple MPS via ``.to(device)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from memory_gym.tasks.generators import _make_generator
from memory_gym.tasks.regime_reactivation import (
    _normalize_f64,
    _qr_orthonormal,
    _sample_dispersed_unit_vectors,
    _sample_unit_orthogonal_to,
)

_EPS = 1e-12

# Evaluator-only regime lineage IDs for Part A (4-phase ABDA streams).
REGIME_PAD = -1
REGIME_A = 0
REGIME_B = 1
REGIME_C = 2
REGIME_D = 3


def _sample_unit_orthogonal_to_pair(
    ref1: torch.Tensor,
    ref2: torch.Tensor,
    gen: torch.Generator,
    avoid: torch.Tensor | None = None,
    num_candidates: int = 32,
) -> torch.Tensor:
    """Sample a float64 unit vector orthogonal to both ``ref1`` and ``ref2``.

    Inputs ``ref1, ref2`` have shape ``(B, dim)`` with ``dim >= 3``.
    If ``ref1`` and ``ref2`` are collinear (or ``dim == 2``), falls back cleanly
    to orthogonality against ``ref1``.
    """
    batch_size, dim = ref1.shape
    if dim < 3:
        return _sample_unit_orthogonal_to(ref1, gen, avoid=avoid, num_candidates=num_candidates)

    e1 = _normalize_f64(ref1)
    r2_perp = ref2 - (ref2 * e1).sum(dim=-1, keepdim=True) * e1
    r2_norm = torch.linalg.vector_norm(r2_perp, dim=-1, keepdim=True)
    has_e2 = r2_norm > 1e-6
    e2 = torch.where(has_e2, r2_perp / r2_norm.clamp(min=_EPS), torch.zeros_like(r2_perp))

    cand = torch.randn(
        (batch_size, num_candidates, dim),
        generator=gen,
        dtype=torch.float64,
    )
    e1_u = e1.unsqueeze(1)
    e2_u = e2.unsqueeze(1)
    cand = cand - (cand * e1_u).sum(dim=-1, keepdim=True) * e1_u
    cand = cand - (cand * e2_u).sum(dim=-1, keepdim=True) * e2_u
    norms = torch.linalg.vector_norm(cand, dim=-1, keepdim=True)

    # Deterministic fallback from standard basis vectors orthogonalized against (e1, e2).
    fallback = torch.zeros_like(cand)
    best_fb_norm = torch.zeros_like(norms)
    for axis in range(min(dim, 4)):
        probe = torch.zeros_like(cand)
        probe[..., axis] = 1.0
        probe = probe - (probe * e1_u).sum(dim=-1, keepdim=True) * e1_u
        probe = probe - (probe * e2_u).sum(dim=-1, keepdim=True) * e2_u
        p_norm = torch.linalg.vector_norm(probe, dim=-1, keepdim=True)
        better = p_norm > best_fb_norm
        fallback = torch.where(better, probe, fallback)
        best_fb_norm = torch.where(better, p_norm, best_fb_norm)

    cand = torch.where(norms > 1e-6, cand, fallback)
    cand = _normalize_f64(cand)

    if avoid is None or avoid.shape[1] == 0:
        return cand[:, 0, :]

    dists = torch.cdist(cand, avoid)
    min_dists = dists.min(dim=-1).values
    best_idx = min_dists.argmax(dim=-1)
    batch_idx = torch.arange(batch_size, device=cand.device)
    return cand[batch_idx, best_idx]


# ---------------------------------------------------------------------------
# Part A: 4-Phase Paired ABDA / ABCA / CBDA / NO_SWITCH Streams
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ABDAStream:
    """Single-condition 4-phase streaming batch with evaluator-only metadata.

    Streaming policies must ONLY read ``keys``, ``values``, and ``valid_mask``
    in causal prequential order. ``regime_ids``, ``phase_ids``, transitions,
    and true rules are strictly evaluator-only metadata.

    Regime lineage ID encoding in ``regime_ids``:
        ``0 = A``, ``1 = B``, ``2 = C``, ``3 = D``, ``-1 = pad``.
    """

    keys: torch.Tensor
    values: torch.Tensor
    true_rules: torch.Tensor
    phase_ids: torch.Tensor
    regime_ids: torch.Tensor
    transition_1: torch.Tensor
    transition_2: torch.Tensor
    transition_3: torch.Tensor
    query_a_keys: torch.Tensor
    query_a_targets: torch.Tensor
    rule_a: torch.Tensor
    rule_b: torch.Tensor
    rule_c: torch.Tensor
    rule_d: torch.Tensor
    valid_mask: torch.Tensor
    total_len: torch.Tensor

    @property
    def clean_values(self) -> torch.Tensor:
        """Evaluator-only noiseless targets ``x_t^T theta_t`` of shape ``(B, T, 1)``."""
        clean = (self.keys * self.true_rules).sum(dim=-1, keepdim=True)
        return torch.where(self.valid_mask.unsqueeze(-1), clean, torch.zeros_like(clean))

    def to(self, device: torch.device | str) -> ABDAStream:
        return ABDAStream(
            keys=self.keys.to(device),
            values=self.values.to(device),
            true_rules=self.true_rules.to(device),
            phase_ids=self.phase_ids.to(device),
            regime_ids=self.regime_ids.to(device),
            transition_1=self.transition_1.to(device),
            transition_2=self.transition_2.to(device),
            transition_3=self.transition_3.to(device),
            query_a_keys=self.query_a_keys.to(device),
            query_a_targets=self.query_a_targets.to(device),
            rule_a=self.rule_a.to(device),
            rule_b=self.rule_b.to(device),
            rule_c=self.rule_c.to(device),
            rule_d=self.rule_d.to(device),
            valid_mask=self.valid_mask.to(device),
            total_len=self.total_len.to(device),
        )


@dataclass(frozen=True)
class PairedABDABatch:
    """Paired 4-phase batch (ABDA, ABCA, CBDA, NO_SWITCH) plus fresh probes."""

    abda: ABDAStream
    abca: ABDAStream
    cbda: ABDAStream
    no_switch: ABDAStream
    probe_a_keys: torch.Tensor
    probe_a_targets: torch.Tensor
    probe_b_keys: torch.Tensor
    probe_b_targets: torch.Tensor
    probe_d_keys: torch.Tensor
    probe_d_targets: torch.Tensor
    noise_std: float
    delta: float
    snr_delta_over_sigma: float
    phase3_len: int
    phase4_len: int

    def to(self, device: torch.device | str) -> PairedABDABatch:
        return PairedABDABatch(
            abda=self.abda.to(device),
            abca=self.abca.to(device),
            cbda=self.cbda.to(device),
            no_switch=self.no_switch.to(device),
            probe_a_keys=self.probe_a_keys.to(device),
            probe_a_targets=self.probe_a_targets.to(device),
            probe_b_keys=self.probe_b_keys.to(device),
            probe_b_targets=self.probe_b_targets.to(device),
            probe_d_keys=self.probe_d_keys.to(device),
            probe_d_targets=self.probe_d_targets.to(device),
            noise_std=self.noise_std,
            delta=self.delta,
            snr_delta_over_sigma=self.snr_delta_over_sigma,
            phase3_len=self.phase3_len,
            phase4_len=self.phase4_len,
        )


def generate_abda_reactivation(
    seed: int,
    batch_size: int,
    *,
    key_dim: int = 8,
    noise_std: float = 0.35,
    snr_delta_over_sigma: float = 1.0,
    phase1_range: tuple[int, int] = (20, 36),
    phase2_range: tuple[int, int] = (20, 36),
    phase3_len: int = 24,
    phase4_len: int = 24,
    num_probes: int = 32,
) -> PairedABDABatch:
    """Generate paired 4-phase ABDA / ABCA / CBDA / NO_SWITCH streams.

    Tests whether reusing or mutating dormant memory during near-match novel
    phase ``D`` damages a subsequent genuine return to ``A`` in Phase 4.

    Geometry:
    - ``A, B, C`` are mutually orthonormal unit vectors in ``R^{key_dim}``.
    - ``D`` is a unit vector orthogonal to ``B`` (and to ``C`` when
      ``key_dim >= 4``) at exact Euclidean distance
      ``||theta_D - theta_A||_2 = delta = snr_delta_over_sigma * noise_std``.

    Exact paired record sharing:
    - ``abda`` (``A -> B -> D -> A``) and ``abca`` (``A -> B -> C -> A``) share
      identical Phase 1 (``A``), Phase 2 (``B``), and Phase 4 (``A``) keys,
      noise, and values, differing ONLY in Phase 3 (``D`` vs. ``C``).
    - ``abda`` and ``cbda`` (``C -> B -> D -> A``) share identical Phase 2
      (``B``), Phase 3 (``D``), and Phase 4 (``A``) keys, noise, and values,
      differing ONLY in Phase 1 (``A`` vs. ``C``).
    - ``no_switch`` (``A -> A -> A -> A``) uses matched randomized lengths and
      keys under constant rule ``A`` with independent Gaussian noise.
    """
    p1_lo, p1_hi = int(phase1_range[0]), int(phase1_range[1])
    p2_lo, p2_hi = int(phase2_range[0]), int(phase2_range[1])
    if (
        batch_size < 1
        or key_dim < 3
        or phase3_len < 1
        or phase4_len < 1
        or num_probes < 1
        or p1_lo < 1
        or p1_hi < p1_lo
        or p2_lo < 1
        or p2_hi < p2_lo
    ):
        raise ValueError(
            "Require positive batch_size, phase3_len, phase4_len, num_probes, "
            "valid phase ranges, and key_dim >= 3."
        )
    if noise_std < 0.0 or snr_delta_over_sigma < 0.0:
        raise ValueError("noise_std and snr_delta_over_sigma must be non-negative.")

    delta = float(snr_delta_over_sigma) * float(noise_std)
    if delta > 2.0:
        raise ValueError(
            f"Euclidean distance delta={delta:.4f} exceeds unit-sphere diameter 2.0."
        )

    gen = _make_generator(seed)

    # Sample orthonormal (A, B, C[, u_perp]) in float64 for tight geometric invariants.
    num_basis = 4 if key_dim >= 4 else 3
    basis = _qr_orthonormal(batch_size, key_dim, num_basis, gen)
    rule_a_f64 = basis[:, :, 0]
    rule_b_f64 = basis[:, :, 1]
    rule_c_f64 = basis[:, :, 2]
    u_perp_f64 = basis[:, :, 3] if key_dim >= 4 else rule_c_f64

    cos_alpha = 1.0 - 0.5 * (delta * delta)
    sin_alpha = math.sqrt(max(0.0, delta * delta - 0.25 * (delta**4)))
    rule_d_f64 = cos_alpha * rule_a_f64 + sin_alpha * u_perp_f64

    rule_a = rule_a_f64.to(torch.float32)
    rule_b = rule_b_f64.to(torch.float32)
    rule_c = rule_c_f64.to(torch.float32)
    rule_d = rule_d_f64.to(torch.float32)

    # Randomize Phase 1 and Phase 2 dwell times independently per history.
    phase1_len = torch.randint(p1_lo, p1_hi + 1, (batch_size,), generator=gen, dtype=torch.int64)
    phase2_len = torch.randint(p2_lo, p2_hi + 1, (batch_size,), generator=gen, dtype=torch.int64)
    transition_1 = phase1_len
    transition_2 = phase1_len + phase2_len
    transition_3 = transition_2 + int(phase3_len)
    total_len = transition_3 + int(phase4_len)
    max_len = int(total_len.max().item())

    t_grid = torch.arange(max_len, dtype=torch.int64).unsqueeze(0)
    in_p1 = t_grid < transition_1.unsqueeze(1)
    in_p2 = (t_grid >= transition_1.unsqueeze(1)) & (t_grid < transition_2.unsqueeze(1))
    in_p3 = (t_grid >= transition_2.unsqueeze(1)) & (t_grid < transition_3.unsqueeze(1))
    in_p4 = (t_grid >= transition_3.unsqueeze(1)) & (t_grid < total_len.unsqueeze(1))
    valid_mask = t_grid < total_len.unsqueeze(1)

    phase_ids = torch.full((batch_size, max_len), REGIME_PAD, dtype=torch.int64)
    phase_ids = torch.where(in_p1, torch.zeros_like(phase_ids), phase_ids)
    phase_ids = torch.where(in_p2, torch.ones_like(phase_ids), phase_ids)
    phase_ids = torch.where(in_p3, torch.full_like(phase_ids, 2), phase_ids)
    phase_ids = torch.where(in_p4, torch.full_like(phase_ids, 3), phase_ids)

    keys = torch.randn((batch_size, max_len, key_dim), generator=gen, dtype=torch.float32)
    keys = torch.where(valid_mask.unsqueeze(-1), keys, torch.zeros_like(keys))

    shared_noise = (
        torch.randn((batch_size, max_len, 1), generator=gen, dtype=torch.float32)
        * float(noise_std)
    )
    shared_noise = torch.where(
        valid_mask.unsqueeze(-1), shared_noise, torch.zeros_like(shared_noise)
    )
    no_switch_noise = (
        torch.randn((batch_size, max_len, 1), generator=gen, dtype=torch.float32)
        * float(noise_std)
    )
    no_switch_noise = torch.where(
        valid_mask.unsqueeze(-1), no_switch_noise, torch.zeros_like(no_switch_noise)
    )

    # Fresh evaluator-only probes (noise-free targets for A, B, and D).
    probe_keys = torch.randn(
        (batch_size, num_probes, key_dim), generator=gen, dtype=torch.float32
    )
    probe_a_targets = probe_keys @ rule_a.unsqueeze(-1)
    probe_b_targets = probe_keys @ rule_b.unsqueeze(-1)
    probe_d_targets = probe_keys @ rule_d.unsqueeze(-1)

    def _build_stream(
        p1_rule: torch.Tensor,
        p2_rule: torch.Tensor,
        p3_rule: torch.Tensor,
        p4_rule: torch.Tensor,
        p1_id: int,
        p2_id: int,
        p3_id: int,
        p4_id: int,
        noise: torch.Tensor,
    ) -> ABDAStream:
        true_rules = torch.zeros((batch_size, max_len, key_dim), dtype=torch.float32)
        true_rules = torch.where(
            in_p1.unsqueeze(-1), p1_rule.unsqueeze(1).expand(-1, max_len, -1), true_rules
        )
        true_rules = torch.where(
            in_p2.unsqueeze(-1), p2_rule.unsqueeze(1).expand(-1, max_len, -1), true_rules
        )
        true_rules = torch.where(
            in_p3.unsqueeze(-1), p3_rule.unsqueeze(1).expand(-1, max_len, -1), true_rules
        )
        true_rules = torch.where(
            in_p4.unsqueeze(-1), p4_rule.unsqueeze(1).expand(-1, max_len, -1), true_rules
        )

        regime_ids = torch.full((batch_size, max_len), REGIME_PAD, dtype=torch.int64)
        regime_ids = torch.where(in_p1, torch.full_like(regime_ids, p1_id), regime_ids)
        regime_ids = torch.where(in_p2, torch.full_like(regime_ids, p2_id), regime_ids)
        regime_ids = torch.where(in_p3, torch.full_like(regime_ids, p3_id), regime_ids)
        regime_ids = torch.where(in_p4, torch.full_like(regime_ids, p4_id), regime_ids)

        clean = (keys * true_rules).sum(dim=-1, keepdim=True)
        values = torch.where(
            valid_mask.unsqueeze(-1), clean + noise, torch.zeros_like(clean)
        )
        return ABDAStream(
            keys=keys,
            values=values,
            true_rules=true_rules,
            phase_ids=phase_ids,
            regime_ids=regime_ids,
            transition_1=transition_1,
            transition_2=transition_2,
            transition_3=transition_3,
            query_a_keys=probe_keys,
            query_a_targets=probe_a_targets,
            rule_a=rule_a,
            rule_b=rule_b,
            rule_c=rule_c,
            rule_d=rule_d,
            valid_mask=valid_mask,
            total_len=total_len,
        )

    abda = _build_stream(
        rule_a, rule_b, rule_d, rule_a,
        REGIME_A, REGIME_B, REGIME_D, REGIME_A,
        shared_noise,
    )
    abca = _build_stream(
        rule_a, rule_b, rule_c, rule_a,
        REGIME_A, REGIME_B, REGIME_C, REGIME_A,
        shared_noise,
    )
    cbda = _build_stream(
        rule_c, rule_b, rule_d, rule_a,
        REGIME_C, REGIME_B, REGIME_D, REGIME_A,
        shared_noise,
    )
    no_switch = _build_stream(
        rule_a, rule_a, rule_a, rule_a,
        REGIME_A, REGIME_A, REGIME_A, REGIME_A,
        no_switch_noise,
    )

    return PairedABDABatch(
        abda=abda,
        abca=abca,
        cbda=cbda,
        no_switch=no_switch,
        probe_a_keys=probe_keys,
        probe_a_targets=probe_a_targets,
        probe_b_keys=probe_keys,
        probe_b_targets=probe_b_targets,
        probe_d_keys=probe_keys,
        probe_d_targets=probe_d_targets,
        noise_std=float(noise_std),
        delta=delta,
        snr_delta_over_sigma=float(snr_delta_over_sigma),
        phase3_len=int(phase3_len),
        phase4_len=int(phase4_len),
    )


# ---------------------------------------------------------------------------
# Part B: Falsifiable Relearning-Cost Reversal Benchmark
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RelearningReversalStream:
    """Single-condition multi-regime stream with anisotropic return observability.

    Streaming policies must ONLY read ``keys``, ``values``, and ``valid_mask``
    in causal prequential order (or ``regime_ids`` ONLY in explicit supplied-ID
    ablation mode). All rule vectors, transitions, and evaluation queries are
    evaluator-only metadata.

    Regime lineage ID encoding in ``regime_ids``:
        - ``0 .. num_regimes - 1``: initial regimes ``R_0 .. R_{M-1}``
        - ``num_regimes``: cold control replacement rule ``C``
        - ``num_regimes + 1``: near-match novel distractor ``D`` (causal streams)
    """

    keys: torch.Tensor
    values: torch.Tensor
    true_rules: torch.Tensor
    phase_ids: torch.Tensor
    regime_ids: torch.Tensor
    transition_times: torch.Tensor
    init_end: torch.Tensor
    return_start: torch.Tensor
    novel_d_start: torch.Tensor | None
    total_len: torch.Tensor
    valid_mask: torch.Tensor
    return_regime_id: torch.Tensor
    return_rule: torch.Tensor
    rules: torch.Tensor
    control_rule: torch.Tensor
    rule_d: torch.Tensor | None
    basis: torch.Tensor
    return_lambdas: torch.Tensor
    eval_query_keys: torch.Tensor
    eval_query_targets: torch.Tensor
    shared_rank: int

    @property
    def clean_values(self) -> torch.Tensor:
        """Evaluator-only noiseless targets ``x_t^T theta_t`` of shape ``(B, T, 1)``."""
        clean = (self.keys * self.true_rules).sum(dim=-1, keepdim=True)
        return torch.where(self.valid_mask.unsqueeze(-1), clean, torch.zeros_like(clean))

    @property
    def transition_2(self) -> torch.Tensor:
        """Alias for ``return_start`` for uniform stream evaluation."""
        return self.return_start

    @property
    def rule_a(self) -> torch.Tensor:
        """Alias for ``return_rule`` of shape ``(B, key_dim)``."""
        return self.return_rule

    @property
    def query_a_keys(self) -> torch.Tensor:
        """Alias for isotropic evaluation queries ``eval_query_keys``."""
        return self.eval_query_keys

    @property
    def query_a_targets(self) -> torch.Tensor:
        """Alias for noise-free evaluation targets ``eval_query_targets``."""
        return self.eval_query_targets

    @property
    def subspace_basis(self) -> torch.Tensor:
        """Shared orthonormal basis ``U_shared`` of shape ``(B, d, shared_rank)``."""
        return self.basis[:, :, : self.shared_rank]

    def to(self, device: torch.device | str) -> RelearningReversalStream:
        return RelearningReversalStream(
            keys=self.keys.to(device),
            values=self.values.to(device),
            true_rules=self.true_rules.to(device),
            phase_ids=self.phase_ids.to(device),
            regime_ids=self.regime_ids.to(device),
            transition_times=self.transition_times.to(device),
            init_end=self.init_end.to(device),
            return_start=self.return_start.to(device),
            novel_d_start=(
                None if self.novel_d_start is None else self.novel_d_start.to(device)
            ),
            total_len=self.total_len.to(device),
            valid_mask=self.valid_mask.to(device),
            return_regime_id=self.return_regime_id.to(device),
            return_rule=self.return_rule.to(device),
            rules=self.rules.to(device),
            control_rule=self.control_rule.to(device),
            rule_d=None if self.rule_d is None else self.rule_d.to(device),
            basis=self.basis.to(device),
            return_lambdas=self.return_lambdas.to(device),
            eval_query_keys=self.eval_query_keys.to(device),
            eval_query_targets=self.eval_query_targets.to(device),
            shared_rank=self.shared_rank,
        )


@dataclass(frozen=True)
class RelearningReversalBatch:
    """Paired relearning-cost reversal batch (``obs_g1`` vs. ``obs_g2``).

    Holds rules, initial isotropic stream records, and isotropic evaluation
    queries 100% identical across ``obs_g1`` and ``obs_g2``, swapping ONLY
    the return-phase observation covariance between Group 1 and Group 2.
    """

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
    rules: torch.Tensor
    return_regime_id: torch.Tensor
    return_rule: torch.Tensor
    control_rule: torch.Tensor
    rule_d: torch.Tensor | None
    basis: torch.Tensor
    shared_basis: torch.Tensor
    g1_basis: torch.Tensor
    g2_basis: torch.Tensor
    eval_query_keys: torch.Tensor
    eval_query_targets: torch.Tensor
    prior_vars: torch.Tensor
    query_vars: torch.Tensor
    lambdas_g1: torch.Tensor
    lambdas_g2: torch.Tensor
    lambdas_iso: torch.Tensor
    num_regimes: int
    key_dim: int
    shared_rank: int
    group_dim: int
    shared_indices: tuple[int, ...]
    g1_indices: tuple[int, ...]
    g2_indices: tuple[int, ...]
    residual_energy: float
    noise_std: float
    fast_var: float
    slow_var: float
    init_phase_len: int
    return_len: int
    novel_d_len: int
    delta: float
    snr_delta_over_sigma: float
    random_basis: bool

    def to(self, device: torch.device | str) -> RelearningReversalBatch:
        return RelearningReversalBatch(
            obs_g1=self.obs_g1.to(device),
            obs_g2=self.obs_g2.to(device),
            control_obs_g1=self.control_obs_g1.to(device),
            control_obs_g2=self.control_obs_g2.to(device),
            obs_iso=self.obs_iso.to(device),
            control_obs_iso=self.control_obs_iso.to(device),
            causal_obs_g1=(
                None if self.causal_obs_g1 is None else self.causal_obs_g1.to(device)
            ),
            causal_obs_g2=(
                None if self.causal_obs_g2 is None else self.causal_obs_g2.to(device)
            ),
            causal_control_obs_g1=(
                None
                if self.causal_control_obs_g1 is None
                else self.causal_control_obs_g1.to(device)
            ),
            causal_control_obs_g2=(
                None
                if self.causal_control_obs_g2 is None
                else self.causal_control_obs_g2.to(device)
            ),
            rules=self.rules.to(device),
            return_regime_id=self.return_regime_id.to(device),
            return_rule=self.return_rule.to(device),
            control_rule=self.control_rule.to(device),
            rule_d=None if self.rule_d is None else self.rule_d.to(device),
            basis=self.basis.to(device),
            shared_basis=self.shared_basis.to(device),
            g1_basis=self.g1_basis.to(device),
            g2_basis=self.g2_basis.to(device),
            eval_query_keys=self.eval_query_keys.to(device),
            eval_query_targets=self.eval_query_targets.to(device),
            prior_vars=self.prior_vars.to(device),
            query_vars=self.query_vars.to(device),
            lambdas_g1=self.lambdas_g1.to(device),
            lambdas_g2=self.lambdas_g2.to(device),
            lambdas_iso=self.lambdas_iso.to(device),
            num_regimes=self.num_regimes,
            key_dim=self.key_dim,
            shared_rank=self.shared_rank,
            group_dim=self.group_dim,
            shared_indices=self.shared_indices,
            g1_indices=self.g1_indices,
            g2_indices=self.g2_indices,
            residual_energy=self.residual_energy,
            noise_std=self.noise_std,
            fast_var=self.fast_var,
            slow_var=self.slow_var,
            init_phase_len=self.init_phase_len,
            return_len=self.return_len,
            novel_d_len=self.novel_d_len,
            delta=self.delta,
            snr_delta_over_sigma=self.snr_delta_over_sigma,
            random_basis=self.random_basis,
        )


def generate_relearning_reversal(
    seed: int,
    batch_size: int,
    *,
    num_regimes: int = 6,
    key_dim: int = 8,
    shared_rank: int = 4,
    residual_energy: float = 0.5,
    noise_std: float = 0.35,
    fast_var: float = 2.0,
    slow_var: float = 0.05,
    init_phase_len: int = 28,
    return_len: int = 24,
    num_queries: int = 32,
    include_near_novel_d: bool = True,
    snr_delta_over_sigma: float = 1.0,
    randomize_return_regime: bool = True,
    novel_d_len: int | None = None,
    random_basis: bool = False,
) -> RelearningReversalBatch:
    """Generate paired relearning-cost reversal streams (``obs_g1`` vs. ``obs_g2``).

    Decomposes ``R^{key_dim}`` into an orthogonal frame
    ``Q = [U_shared (r), E_G1 (g), E_G2 (g)]`` where ``2*g = key_dim - r``.
    By default ``random_basis=False`` uses canonical feature coordinates
    ``Q = I_d`` (shared = ``[0..r-1]``, Group 1 = ``[r..r+g-1]``, Group 2 =
    ``[r+g..d-1]``) so online coordinate allocators operate strictly on raw
    observed coordinates with zero hidden basis side-channel. Setting
    ``random_basis=True`` samples a Haar-random orthogonal ``Q`` per history.

    Every regime ``m in {0, ..., M-1}`` is constructed with exact unit norm and
    strictly equal Group 1 / Group 2 energy:
        theta_m = sqrt(1 - alpha) * theta_{m,shared}
                + sqrt(alpha / 2) * theta_{m,G1}
                + sqrt(alpha / 2) * theta_{m,G2}
    where ``alpha = residual_energy in [0, 1]``.

    Initial stream (``M`` regimes) uses isotropic inputs ``x_t ~ N(0, I_d)``
    so shared, Group 1, and Group 2 coordinates are equally well estimated prior
    to parking. On return to ``return_regime_id``:
    - ``obs_g1``: ``lambda_shared = 1.0, lambda_G1 = fast_var, lambda_G2 = slow_var``
    - ``obs_g2``: ``lambda_shared = 1.0, lambda_G1 = slow_var, lambda_G2 = fast_var``
    - ``obs_iso``: ``lambda_j = 1.0`` for all coordinates (isotropic control).
    All three share the EXACT same rules, initial stream records, and isotropic
    evaluation queries ``eval_query_keys ~ N(0, I_d)``.

    When ``include_near_novel_d=True``, also constructs ``causal_obs_g1`` and
    ``causal_obs_g2`` (plus cold controls) that insert a near-match novel phase
    ``D`` (at exact distance ``||theta_D - theta_ret||_2 = delta``) with shared
    isotropic inputs before the genuine return phase.
    """
    m = int(num_regimes)
    d = int(key_dim)
    r = int(shared_rank)
    alpha = float(residual_energy)
    d_len = int(return_len if novel_d_len is None else novel_d_len)

    if (
        batch_size < 1
        or m < 2
        or r < 1
        or d < r + 2
        or (d - r) % 2 != 0
        or init_phase_len < 1
        or return_len < 1
        or d_len < 1
        or num_queries < 1
    ):
        raise ValueError(
            "Require batch_size >= 1, num_regimes >= 2, shared_rank >= 1, "
            "key_dim >= shared_rank + 2 with even residual dim (key_dim - shared_rank), "
            "and positive init_phase_len, return_len, novel_d_len, num_queries."
        )
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"residual_energy must be in [0, 1], got {alpha}.")
    if noise_std < 0.0 or fast_var <= 0.0 or slow_var <= 0.0 or snr_delta_over_sigma < 0.0:
        raise ValueError(
            "Require noise_std >= 0, fast_var > 0, slow_var > 0, snr_delta_over_sigma >= 0."
        )

    delta = float(snr_delta_over_sigma) * float(noise_std)
    if delta > 2.0:
        raise ValueError(
            f"Euclidean distance delta={delta:.4f} exceeds unit-sphere diameter 2.0."
        )

    g = (d - r) // 2
    gen = _make_generator(seed)
    batch_idx = torch.arange(batch_size, dtype=torch.int64)

    # Orthogonal decomposition Q = [U_shared (r), E_G1 (g), E_G2 (g)].
    if random_basis:
        q_f64 = _qr_orthonormal(batch_size, d, d, gen)  # (B, d, d)
    else:
        q_f64 = (
            torch.eye(d, dtype=torch.float64)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .clone()
        )

    # Sample dispersed unit vectors inside shared, G1, and G2 subspaces.
    u_shared = _sample_dispersed_unit_vectors(batch_size, m, r, gen)  # (B, M, r)
    u_g1 = _sample_dispersed_unit_vectors(batch_size, m, g, gen)  # (B, M, g)
    u_g2 = _sample_dispersed_unit_vectors(batch_size, m, g, gen)  # (B, M, g)

    w_shared = math.sqrt(max(0.0, 1.0 - alpha))
    w_group = math.sqrt(max(0.0, 0.5 * alpha))

    rule_coords_f64 = torch.cat(
        [w_shared * u_shared, w_group * u_g1, w_group * u_g2], dim=-1
    )  # (B, M, d)
    rules_f64 = torch.einsum("bdj,bmj->bmd", q_f64, rule_coords_f64)

    # Select returning regime id in {0, ..., M - 2} (never the last active regime M - 1).
    if randomize_return_regime:
        return_regime_id = torch.randint(
            0, m - 1, (batch_size,), generator=gen, dtype=torch.int64
        )
    else:
        return_regime_id = torch.zeros((batch_size,), dtype=torch.int64)

    ret_shared = u_shared[batch_idx, return_regime_id]  # (B, r)
    ret_g1 = u_g1[batch_idx, return_regime_id]  # (B, g)
    ret_g2 = u_g2[batch_idx, return_regime_id]  # (B, g)
    return_rule_f64 = rules_f64[batch_idx, return_regime_id]  # (B, d)
    last_rule_f64 = rules_f64[:, -1, :]  # (B, d)

    # Cold control rule: orthogonal to return_rule with matched group energy when r, g >= 2.
    if r >= 2 and g >= 2:
        c_shared = _sample_unit_orthogonal_to(ret_shared, gen, avoid=u_shared)
        c_g1 = _sample_unit_orthogonal_to(ret_g1, gen)
        c_g2 = _sample_unit_orthogonal_to(ret_g2, gen)
        ctrl_coords_f64 = torch.cat(
            [w_shared * c_shared, w_group * c_g1, w_group * c_g2], dim=-1
        )
        control_rule_f64 = torch.einsum("bdj,bj->bd", q_f64, ctrl_coords_f64)
    else:
        control_rule_f64 = _sample_unit_orthogonal_to(
            return_rule_f64, gen, avoid=rules_f64
        )

    # Optional near-match novel rule D at exact distance delta from return_rule.
    if include_near_novel_d:
        u_perp_d = _sample_unit_orthogonal_to_pair(
            return_rule_f64, last_rule_f64, gen, avoid=rules_f64
        )
        cos_a = 1.0 - 0.5 * (delta * delta)
        sin_a = math.sqrt(max(0.0, delta * delta - 0.25 * (delta**4)))
        rule_d_f64 = cos_a * return_rule_f64 + sin_a * u_perp_d
        rule_d: torch.Tensor | None = rule_d_f64.to(torch.float32)
    else:
        rule_d_f64 = None
        rule_d = None

    rules = rules_f64.to(torch.float32)
    return_rule = return_rule_f64.to(torch.float32)
    control_rule = control_rule_f64.to(torch.float32)
    basis = q_f64.to(torch.float32)
    shared_basis = basis[:, :, :r].contiguous()
    g1_basis = basis[:, :, r : r + g].contiguous()
    g2_basis = basis[:, :, r + g :].contiguous()

    # Variance vectors in the Q-basis.
    prior_vars = torch.tensor(
        [(1.0 - alpha) / r] * r + [(0.5 * alpha) / g] * g + [(0.5 * alpha) / g] * g,
        dtype=torch.float32,
    )
    query_vars = torch.ones((d,), dtype=torch.float32)
    lambdas_g1 = torch.tensor(
        [1.0] * r + [float(fast_var)] * g + [float(slow_var)] * g, dtype=torch.float32
    )
    lambdas_g2 = torch.tensor(
        [1.0] * r + [float(slow_var)] * g + [float(fast_var)] * g, dtype=torch.float32
    )
    lambdas_iso = torch.ones((d,), dtype=torch.float32)

    # Initial stream: M regimes with strictly isotropic inputs x_t ~ N(0, I_d).
    init_len = m * int(init_phase_len)
    init_keys = torch.randn(
        (batch_size, init_len, d), generator=gen, dtype=torch.float32
    )
    init_noise = (
        torch.randn((batch_size, init_len, 1), generator=gen, dtype=torch.float32)
        * float(noise_std)
    )

    init_true_rules = torch.empty((batch_size, init_len, d), dtype=torch.float32)
    init_phase_ids = torch.empty((batch_size, init_len), dtype=torch.int64)
    init_regime_ids = torch.empty((batch_size, init_len), dtype=torch.int64)
    for idx in range(m):
        start = idx * int(init_phase_len)
        end = start + int(init_phase_len)
        init_true_rules[:, start:end, :] = (
            rules[:, idx, :].unsqueeze(1).expand(-1, int(init_phase_len), -1)
        )
        init_phase_ids[:, start:end] = idx
        init_regime_ids[:, start:end] = idx

    # Cold control initial stream replaces ONLY return_regime_id's phase with control_rule.
    ctrl_init_true_rules = init_true_rules.clone()
    ctrl_init_regime_ids = init_regime_ids.clone()
    ctrl_id = m
    novel_d_id = m + 1
    for b in range(batch_size):
        ret_idx = int(return_regime_id[b].item())
        start = ret_idx * int(init_phase_len)
        end = start + int(init_phase_len)
        ctrl_init_true_rules[b, start:end, :] = control_rule[b].unsqueeze(0)
        ctrl_init_regime_ids[b, start:end] = ctrl_id

    # Shared return standard normal coordinates + noise (common random numbers across conditions).
    ret_z = torch.randn(
        (batch_size, int(return_len), d), generator=gen, dtype=torch.float32
    )
    ret_noise = (
        torch.randn((batch_size, int(return_len), 1), generator=gen, dtype=torch.float32)
        * float(noise_std)
    )

    def _project_return_keys(z: torch.Tensor, lambdas: torch.Tensor) -> torch.Tensor:
        scaled = z * lambdas.sqrt().view(1, 1, d)
        if not random_basis:
            return scaled
        return torch.einsum("bdj,btj->btd", basis, scaled)

    ret_keys_g1 = _project_return_keys(ret_z, lambdas_g1)
    ret_keys_g2 = _project_return_keys(ret_z, lambdas_g2)
    ret_keys_iso = _project_return_keys(ret_z, lambdas_iso)

    ret_true_rules = return_rule.unsqueeze(1).expand(-1, int(return_len), -1)
    ret_regime_ids = return_regime_id.unsqueeze(1).expand(-1, int(return_len))

    # Shared isotropic evaluation queries x ~ N(0, I_d) for exact population MSE evaluation.
    eval_query_keys = torch.randn(
        (batch_size, int(num_queries), d), generator=gen, dtype=torch.float32
    )
    eval_query_targets = eval_query_keys @ return_rule.unsqueeze(-1)

    init_end_tensor = torch.full((batch_size,), init_len, dtype=torch.int64)
    std_transitions = (
        torch.arange(1, m + 1, dtype=torch.int64) * int(init_phase_len)
    ).unsqueeze(0).expand(batch_size, -1).clone()

    def _build_standard_stream(
        ret_keys: torch.Tensor,
        lambdas: torch.Tensor,
        *,
        is_control: bool,
    ) -> RelearningReversalStream:
        t_total = init_len + int(return_len)
        keys = torch.cat([init_keys, ret_keys], dim=1)
        noise = torch.cat([init_noise, ret_noise], dim=1)
        t_rules = torch.cat(
            [ctrl_init_true_rules if is_control else init_true_rules, ret_true_rules],
            dim=1,
        )
        p_ids = torch.cat(
            [init_phase_ids, torch.full((batch_size, int(return_len)), m, dtype=torch.int64)],
            dim=1,
        )
        r_ids = torch.cat(
            [ctrl_init_regime_ids if is_control else init_regime_ids, ret_regime_ids],
            dim=1,
        )
        values = (keys * t_rules).sum(dim=-1, keepdim=True) + noise
        return RelearningReversalStream(
            keys=keys,
            values=values,
            true_rules=t_rules,
            phase_ids=p_ids,
            regime_ids=r_ids,
            transition_times=std_transitions,
            init_end=init_end_tensor,
            return_start=init_end_tensor,
            novel_d_start=None,
            total_len=torch.full((batch_size,), t_total, dtype=torch.int64),
            valid_mask=torch.ones((batch_size, t_total), dtype=torch.bool),
            return_regime_id=return_regime_id,
            return_rule=return_rule,
            rules=rules,
            control_rule=control_rule,
            rule_d=rule_d,
            basis=basis,
            return_lambdas=lambdas,
            eval_query_keys=eval_query_keys,
            eval_query_targets=eval_query_targets,
            shared_rank=r,
        )

    obs_g1 = _build_standard_stream(ret_keys_g1, lambdas_g1, is_control=False)
    obs_g2 = _build_standard_stream(ret_keys_g2, lambdas_g2, is_control=False)
    control_obs_g1 = _build_standard_stream(ret_keys_g1, lambdas_g1, is_control=True)
    control_obs_g2 = _build_standard_stream(ret_keys_g2, lambdas_g2, is_control=True)
    obs_iso = _build_standard_stream(ret_keys_iso, lambdas_iso, is_control=False)
    control_obs_iso = _build_standard_stream(ret_keys_iso, lambdas_iso, is_control=True)

    # Optional causal D -> A return streams (identical isotropic D prefix across obs_g1/obs_g2).
    if include_near_novel_d and rule_d is not None:
        d_keys = torch.randn(
            (batch_size, d_len, d), generator=gen, dtype=torch.float32
        )
        d_noise = (
            torch.randn((batch_size, d_len, 1), generator=gen, dtype=torch.float32)
            * float(noise_std)
        )
        d_true_rules = rule_d.unsqueeze(1).expand(-1, d_len, -1)
        d_phase_ids = torch.full((batch_size, d_len), m, dtype=torch.int64)
        d_regime_ids = torch.full((batch_size, d_len), novel_d_id, dtype=torch.int64)
        causal_return_start = torch.full((batch_size,), init_len + d_len, dtype=torch.int64)
        causal_transitions = torch.cat(
            [std_transitions, causal_return_start.unsqueeze(1)], dim=1
        )

        def _build_causal_stream(
            ret_keys: torch.Tensor,
            lambdas: torch.Tensor,
            *,
            is_control: bool,
        ) -> RelearningReversalStream:
            t_total = init_len + d_len + int(return_len)
            keys = torch.cat([init_keys, d_keys, ret_keys], dim=1)
            noise = torch.cat([init_noise, d_noise, ret_noise], dim=1)
            t_rules = torch.cat(
                [
                    ctrl_init_true_rules if is_control else init_true_rules,
                    d_true_rules,
                    ret_true_rules,
                ],
                dim=1,
            )
            p_ids = torch.cat(
                [
                    init_phase_ids,
                    d_phase_ids,
                    torch.full((batch_size, int(return_len)), m + 1, dtype=torch.int64),
                ],
                dim=1,
            )
            r_ids = torch.cat(
                [
                    ctrl_init_regime_ids if is_control else init_regime_ids,
                    d_regime_ids,
                    ret_regime_ids,
                ],
                dim=1,
            )
            values = (keys * t_rules).sum(dim=-1, keepdim=True) + noise
            return RelearningReversalStream(
                keys=keys,
                values=values,
                true_rules=t_rules,
                phase_ids=p_ids,
                regime_ids=r_ids,
                transition_times=causal_transitions,
                init_end=init_end_tensor,
                return_start=causal_return_start,
                novel_d_start=init_end_tensor,
                total_len=torch.full((batch_size,), t_total, dtype=torch.int64),
                valid_mask=torch.ones((batch_size, t_total), dtype=torch.bool),
                return_regime_id=return_regime_id,
                return_rule=return_rule,
                rules=rules,
                control_rule=control_rule,
                rule_d=rule_d,
                basis=basis,
                return_lambdas=lambdas,
                eval_query_keys=eval_query_keys,
                eval_query_targets=eval_query_targets,
                shared_rank=r,
            )

        causal_obs_g1: RelearningReversalStream | None = _build_causal_stream(
            ret_keys_g1, lambdas_g1, is_control=False
        )
        causal_obs_g2: RelearningReversalStream | None = _build_causal_stream(
            ret_keys_g2, lambdas_g2, is_control=False
        )
        causal_control_obs_g1: RelearningReversalStream | None = _build_causal_stream(
            ret_keys_g1, lambdas_g1, is_control=True
        )
        causal_control_obs_g2: RelearningReversalStream | None = _build_causal_stream(
            ret_keys_g2, lambdas_g2, is_control=True
        )
    else:
        causal_obs_g1 = None
        causal_obs_g2 = None
        causal_control_obs_g1 = None
        causal_control_obs_g2 = None

    return RelearningReversalBatch(
        obs_g1=obs_g1,
        obs_g2=obs_g2,
        control_obs_g1=control_obs_g1,
        control_obs_g2=control_obs_g2,
        obs_iso=obs_iso,
        control_obs_iso=control_obs_iso,
        causal_obs_g1=causal_obs_g1,
        causal_obs_g2=causal_obs_g2,
        causal_control_obs_g1=causal_control_obs_g1,
        causal_control_obs_g2=causal_control_obs_g2,
        rules=rules,
        return_regime_id=return_regime_id,
        return_rule=return_rule,
        control_rule=control_rule,
        rule_d=rule_d,
        basis=basis,
        shared_basis=shared_basis,
        g1_basis=g1_basis,
        g2_basis=g2_basis,
        eval_query_keys=eval_query_keys,
        eval_query_targets=eval_query_targets,
        prior_vars=prior_vars,
        query_vars=query_vars,
        lambdas_g1=lambdas_g1,
        lambdas_g2=lambdas_g2,
        lambdas_iso=lambdas_iso,
        num_regimes=m,
        key_dim=d,
        shared_rank=r,
        group_dim=g,
        shared_indices=tuple(range(0, r)),
        g1_indices=tuple(range(r, r + g)),
        g2_indices=tuple(range(r + g, d)),
        residual_energy=alpha,
        noise_std=float(noise_std),
        fast_var=float(fast_var),
        slow_var=float(slow_var),
        init_phase_len=int(init_phase_len),
        return_len=int(return_len),
        novel_d_len=d_len if include_near_novel_d else 0,
        delta=delta,
        snr_delta_over_sigma=float(snr_delta_over_sigma),
        random_basis=bool(random_basis),
    )


# ---------------------------------------------------------------------------
# Part C: Exact Analytical Predictors & Evaluation Helpers
# ---------------------------------------------------------------------------


def _safe_to(t: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Device+dtype conversion safe across CPU float64 <-> Apple MPS float32."""
    if device.type == "mps":
        return t.to(dtype=dtype).to(device=device)
    return t.to(device=device).to(dtype=dtype)


def exact_population_mse(
    w_hat: torch.Tensor,
    true_rule: torch.Tensor,
    query_vars: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact noise-free population query excess MSE ``E_x[(x^T (w_hat - theta))^2]``.

    Under isotropic queries ``x ~ N(0, I_d)`` (``query_vars=None``), this is
    identically ``||w_hat - true_rule||_2^2`` with zero Monte Carlo variance.
    Supports arbitrary leading batch/time dimensions ``(..., d)``.
    """
    diff_sq = (w_hat - true_rule).pow(2)
    if query_vars is not None:
        diff_sq = diff_sq * _safe_to(query_vars, diff_sq.device, diff_sq.dtype)
    return diff_sq.sum(dim=-1)


def _to_f64_1d(values: Sequence[float] | torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        t = values.detach().to(device="cpu").to(dtype=torch.float64).reshape(-1)
    else:
        t = torch.tensor(list(values), dtype=torch.float64).reshape(-1)
    if t.numel() == 0:
        raise ValueError(f"{name} must be non-empty.")
    return t


def estimate_stored_variance(
    prior_vars: Sequence[float] | torch.Tensor,
    n_init: int,
    noise_std: float,
    *,
    init_lambdas: Sequence[float] | torch.Tensor | None = None,
    mc_samples: int = 2048,
    mc_seed: int = 17,
) -> list[float]:
    """Expected per-coordinate posterior error variance after ``n_init`` observations.

    Computes the exact finite-sample Wishart expectation
    ``E_X[diag((diag(prior_vars^-1) + X^T X / sigma^2)^-1)]`` when ``mc_samples > 0``
    (zero division-by-zero even if some ``prior_vars[j] == 0``), or the diagonal
    lower bound ``prior_vars[j] / (1 + prior_vars[j] * n_init * lam_j / sigma^2)``
    when ``mc_samples == 0``.
    """
    if n_init < 0:
        raise ValueError(f"n_init must be >= 0, got {n_init}")
    if noise_std <= 0.0:
        raise ValueError(f"noise_std must be > 0, got {noise_std}")

    tau = _to_f64_1d(prior_vars, "prior_vars").clamp(min=0.0)
    d = int(tau.numel())
    lam = (
        torch.ones(d, dtype=torch.float64)
        if init_lambdas is None
        else _to_f64_1d(init_lambdas, "init_lambdas").clamp(min=0.0)
    )
    if lam.numel() != d:
        raise ValueError(f"init_lambdas length ({lam.numel()}) != prior_vars ({d}).")

    if n_init == 0:
        return [float(v) for v in tau.tolist()]

    sigma2 = float(noise_std) ** 2
    if mc_samples <= 0:
        diag = tau / (1.0 + tau * (float(n_init) * lam / sigma2))
        return [float(v) for v in diag.tolist()]

    gen = _make_generator(mc_seed)
    x = torch.randn((int(mc_samples), int(n_init), d), generator=gen, dtype=torch.float64)
    x = x * lam.sqrt().view(1, 1, d)
    gram = torch.matmul(x.transpose(-1, -2), x) / sigma2  # (N, d, d)
    s = tau.sqrt()
    eye = torch.eye(d, dtype=torch.float64).unsqueeze(0)
    # Exact zero-safe identity: (D^-1 + G)^-1 = S (I + S G S)^-1 S
    scaled_gram = gram * (s.view(1, d, 1) * s.view(1, 1, d))
    post_cov = torch.linalg.inv(eye + scaled_gram) * (s.view(1, d, 1) * s.view(1, 1, d))
    mean_diag = post_cov.diagonal(dim1=-2, dim2=-1).mean(dim=0)
    return [float(v) for v in mean_diag.tolist()]


def analytical_marginal_relearning_value(
    prior_vars: torch.Tensor,
    stored_vars: torch.Tensor,
    return_lambdas: torch.Tensor,
    query_vars: torch.Tensor,
    noise_std: float,
    horizon: int = 8,
) -> torch.Tensor:
    """Closed-form per-coordinate marginal relearning value ``Delta V_j(H)``.

    Computes for each coordinate ``j``:
        Delta V_j(H) = sum_{k=0}^{H-1} q_j * [
            tau_j^2 / (1 + tau_j^2 * k * lambda_j / sigma^2)
          - tau_{mem,j}^2 / (1 + tau_{mem,j}^2 * k * lambda_j / sigma^2)
        ]

    Supports both 1D ``(d,)`` and batched ``(..., d)`` tensors on CPU or MPS
    (preserves input device and dtype).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if noise_std <= 0.0:
        raise ValueError(f"noise_std must be > 0, got {noise_std}")

    device = prior_vars.device
    dtype = prior_vars.dtype
    tau = prior_vars.clamp(min=0.0).unsqueeze(-1)  # (..., d, 1)
    tau_mem = _safe_to(stored_vars, device, dtype).clamp(min=0.0).unsqueeze(-1)
    lam = _safe_to(return_lambdas, device, dtype).clamp(min=0.0).unsqueeze(-1)
    q = _safe_to(query_vars, device, dtype).clamp(min=0.0)

    k_grid = torch.arange(int(horizon), device=device, dtype=dtype)  # (H,)
    rate = lam * (k_grid / (float(noise_std) ** 2))  # (..., d, H)
    unstored = tau / (1.0 + tau * rate)
    stored = tau_mem / (1.0 + tau_mem * rate)
    return q * (unstored - stored).sum(dim=-1)


def analytical_relearning_mse(
    prior_vars: Sequence[float] | torch.Tensor,
    stored_vars: Sequence[float] | torch.Tensor,
    return_lambdas: Sequence[float] | torch.Tensor,
    query_vars: Sequence[float] | torch.Tensor,
    noise_std: float,
    horizon: int = 8,
    *,
    stored_mask: Sequence[bool] | torch.Tensor | None = None,
    mc_samples: int = 2048,
    mc_seed: int = 0,
) -> dict[str, Any]:
    """Analytical Gaussian posterior excess MSE predictor over steps ``k = 0..H-1``.

    Returns BOTH:
    1. Exact finite-``k`` random-matrix Wishart expectation (``per_step_mse`` /
       ``wishart_per_step_mse`` and ``mean_mse`` / ``wishart_mean_mse``) capturing
       exact rank-``min(k, d)`` update geometry when ``mc_samples > 0``:
           E_{X_k}[tr(diag(q) (diag(tau_eff^-2) + X_k^T X_k / sigma^2)^-1)]
    2. Closed-form diagonal Gaussian precision lower bound (``diag_per_step_mse``
       and ``diag_mean_mse``):
           sum_j q_j * (tau_{eff,j}^-2 + k * lambda_j / sigma^2)^-1
    3. Per-coordinate marginal relearning value ``Delta V_j(H)``
       (``marginal_relearning_value`` and per-step ``marginal_relearning_value_mean``).

    Semantics of ``stored_mask``:
    - If ``stored_mask`` is provided (boolean length-``d``), effective starting
      variance is ``stored_vars[j]`` where ``stored_mask[j]`` is True and
      ``prior_vars[j]`` where False.
    - If ``stored_mask`` is None, ``stored_vars`` is used directly as the
      effective starting variance ``tau_eff`` (so passing ``prior_vars`` on
      unstored coordinates and ``tau_mem`` on stored coordinates works directly).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if noise_std <= 0.0:
        raise ValueError(f"noise_std must be > 0, got {noise_std}")

    tau_prior = _to_f64_1d(prior_vars, "prior_vars").clamp(min=0.0)
    tau_stored = _to_f64_1d(stored_vars, "stored_vars").clamp(min=0.0)
    lam = _to_f64_1d(return_lambdas, "return_lambdas").clamp(min=0.0)
    q = _to_f64_1d(query_vars, "query_vars").clamp(min=0.0)

    d = int(tau_prior.numel())
    if tau_stored.numel() != d or lam.numel() != d or q.numel() != d:
        raise ValueError(
            "prior_vars, stored_vars, return_lambdas, and query_vars must have equal length."
        )

    if stored_mask is not None:
        if isinstance(stored_mask, torch.Tensor):
            mask_t = stored_mask.detach().to(device="cpu").to(dtype=torch.bool).reshape(-1)
        else:
            mask_t = torch.tensor([bool(v) for v in stored_mask], dtype=torch.bool)
        if mask_t.numel() != d:
            raise ValueError(f"stored_mask length ({mask_t.numel()}) != dim ({d}).")
        tau_eff = torch.where(mask_t, tau_stored, tau_prior)
    else:
        tau_eff = tau_stored

    sigma2 = float(noise_std) ** 2
    h = int(horizon)

    # Closed-form diagonal Gaussian precision curve (zero-safe algebraic form).
    k_grid = torch.arange(h, dtype=torch.float64).unsqueeze(0)  # (1, H)
    diag_coord = (
        q.unsqueeze(1)
        * tau_eff.unsqueeze(1)
        / (1.0 + tau_eff.unsqueeze(1) * lam.unsqueeze(1) * k_grid / sigma2)
    )  # (d, H)
    diag_per_step = [float(v) for v in diag_coord.sum(dim=0).tolist()]
    diag_mean = float(sum(diag_per_step) / h)

    # Marginal relearning value Delta V_j(H) (comparing prior_vars vs stored_vars).
    delta_v = analytical_marginal_relearning_value(
        tau_prior, tau_stored, lam, q, float(noise_std), horizon=h
    )
    delta_v_list = [float(v) for v in delta_v.tolist()]
    delta_v_mean_list = [float(v / h) for v in delta_v_list]

    # Exact random-matrix Wishart expectation for finite-k geometry.
    if mc_samples > 0:
        gen = _make_generator(mc_seed)
        x = torch.randn((int(mc_samples), h, d), generator=gen, dtype=torch.float64)
        x = x * lam.sqrt().view(1, 1, d)
        s = tau_eff.sqrt()
        s_outer = s.view(1, d, 1) * s.view(1, 1, d)
        eye = torch.eye(d, dtype=torch.float64).unsqueeze(0)

        wishart_per_step: list[float] = [float((q * tau_eff).sum().item())]
        gram = torch.zeros((int(mc_samples), d, d), dtype=torch.float64)
        for k in range(1, h):
            xk = x[:, k - 1, :]  # (N, d)
            gram = gram + torch.einsum("ni,nj->nij", xk, xk) / sigma2
            post_cov = torch.linalg.inv(eye + gram * s_outer) * s_outer
            mse_k = (post_cov.diagonal(dim1=-2, dim2=-1) * q.unsqueeze(0)).sum(dim=-1).mean()
            wishart_per_step.append(float(mse_k.item()))
        wishart_mean = float(sum(wishart_per_step) / h)
        primary_per_step = wishart_per_step
        primary_mean = wishart_mean
    else:
        wishart_per_step = list(diag_per_step)
        wishart_mean = diag_mean
        primary_per_step = list(diag_per_step)
        primary_mean = diag_mean

    return {
        "per_step_mse": primary_per_step,
        "mean_mse": primary_mean,
        "wishart_per_step_mse": wishart_per_step,
        "wishart_mean_mse": wishart_mean,
        "diag_per_step_mse": diag_per_step,
        "diag_mean_mse": diag_mean,
        "marginal_relearning_value": delta_v_list,
        "marginal_relearning_value_mean": delta_v_mean_list,
        "effective_vars": [float(v) for v in tau_eff.tolist()],
        "horizon": h,
        "noise_std": float(noise_std),
    }


def _student_t_cdf(t_val: float, df: int) -> float:
    """Exact Student-t CDF for integer degrees of freedom ``df >= 1``."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    theta = math.atan(float(t_val) / math.sqrt(float(df)))
    c = math.cos(theta)
    s = math.sin(theta)
    if df == 1:
        return 0.5 + theta / math.pi
    if df % 2 == 1:
        m = (df - 1) // 2
        term = c
        total = term
        for j in range(1, m):
            term *= (2 * j) / (2 * j + 1) * c * c
            total += term
        return 0.5 + (theta + s * total) / math.pi
    m = df // 2
    term = 1.0
    total = term
    for j in range(1, m):
        term *= (2 * j - 1) / (2 * j) * c * c
        total += term
    return 0.5 + 0.5 * s * total


def fixed_norm_bayes_id_error(snr_delta_over_sigma: float, num_steps: int = 8) -> float:
    """Fixed-design Gaussian Bayes error ``Phi(-sqrt(k) * delta / (2 * sigma))``."""
    snr = float(snr_delta_over_sigma)
    k = int(num_steps)
    if snr < 0.0 or k < 0:
        raise ValueError("snr_delta_over_sigma and num_steps must be non-negative.")
    if k == 0 or snr == 0.0:
        return 0.5
    z = -math.sqrt(float(k)) * snr * 0.5
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def exact_chi_bayes_id_error(snr_delta_over_sigma: float, num_steps: int = 8) -> float:
    """Exact Bayes identification error averaged over random Gaussian keys ``x_t ~ N(0, I_d)``.

    Given exact rules ``theta_A, theta_D`` with ``||theta_A - theta_D||_2 = delta``,
    equal priors, and ``k = num_steps`` i.i.d. ``x_t ~ N(0, I_d)``, the random
    signal norm satisfies ``S = sum_{t=1}^k (x_t^T (theta_A - theta_D) / delta)^2 ~ chi^2_k``.
    Hence:
        E_X[Phi(-delta * sqrt(S) / (2 * sigma))] = P(Z / sqrt(S / k) < -sqrt(k) * delta / (2 * sigma))
                                                 = F_{t_k}(-sqrt(k) * delta / (2 * sigma))
    where ``F_{t_k}`` is the exact Student-t CDF with ``k`` degrees of freedom.

    At ``k = 8``:
        ``delta / sigma = 0.5`` -> ``0.2498`` (25.0%)
        ``delta / sigma = 1.0`` -> ``0.0975`` (9.75%)
        ``delta / sigma = 2.0`` -> ``0.0111`` (1.11%)
    """
    snr = float(snr_delta_over_sigma)
    k = int(num_steps)
    if snr < 0.0 or k < 0:
        raise ValueError("snr_delta_over_sigma and num_steps must be non-negative.")
    if k == 0 or snr == 0.0:
        return 0.5
    t_val = -math.sqrt(float(k)) * snr * 0.5
    return _student_t_cdf(t_val, k)


def analytical_bayes_id_error(
    snr_delta_over_sigma: float,
    num_steps: int = 8,
    *,
    exact_random_design: bool = True,
) -> float:
    """Bayes-optimal binary regime identification error between ``theta_A`` and ``theta_D``.

    Defaults to ``exact_random_design=True`` (exact Student-``t_k`` integral over
    ``x_t ~ N(0, I_d)`` via ``exact_chi_bayes_id_error``). Pass
    ``exact_random_design=False`` for the fixed-norm Gaussian approximation
    ``Phi(-sqrt(k) * delta / (2 * sigma))``.
    """
    if exact_random_design:
        return exact_chi_bayes_id_error(snr_delta_over_sigma, num_steps=num_steps)
    return fixed_norm_bayes_id_error(snr_delta_over_sigma, num_steps=num_steps)


__all__ = [
    "REGIME_PAD",
    "REGIME_A",
    "REGIME_B",
    "REGIME_C",
    "REGIME_D",
    "ABDAStream",
    "PairedABDABatch",
    "generate_abda_reactivation",
    "RelearningReversalStream",
    "RelearningReversalBatch",
    "generate_relearning_reversal",
    "exact_population_mse",
    "estimate_stored_variance",
    "analytical_marginal_relearning_value",
    "analytical_relearning_mse",
    "fixed_norm_bayes_id_error",
    "exact_chi_bayes_id_error",
    "analytical_bayes_id_error",
]
