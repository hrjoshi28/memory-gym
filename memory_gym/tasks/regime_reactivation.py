"""Deterministic procedural generators for the Regime Reactivation Study.

Provides two paired streaming benchmarks with strictly separated evaluator-only
metadata (transition boundaries, true rules, and noise-free probes):

1. ``generate_regime_reactivation``: paired 3-phase streams
   (``aba``, ``cba``, ``abd``, ``no_switch``) with randomized hidden transition
   times per history and exact controlled Euclidean separation
   ``||theta_D - theta_A||_2 = delta`` (orthogonal to ``theta_B``).
2. ``generate_multi_regime_eviction``: paired ``M``-prior-regime eviction
   streams (``R_0 -> R_1 -> ... -> R_{M-1} -> R_0`` vs. control replacing
   ``R_0`` with ``C``), supporting both full-rank independent rules and shared
   low-rank subspace rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from memory_gym.tasks.generators import _make_generator

_EPS = 1e-12


def _qr_orthonormal(
    batch_size: int,
    ambient_dim: int,
    num_cols: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Draw Haar-distributed orthonormal columns of shape ``(B, ambient_dim, num_cols)``."""
    draws = torch.randn(
        (batch_size, ambient_dim, num_cols),
        generator=gen,
        dtype=torch.float64,
    )
    directions, triangular = torch.linalg.qr(draws)
    sign = torch.sign(torch.diagonal(triangular, dim1=-2, dim2=-1))
    sign = torch.where(sign >= 0, 1.0, -1.0)
    return directions * sign.unsqueeze(-2)


def _normalize_f64(x: torch.Tensor) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp(min=_EPS)


def _sample_unit_orthogonal_to(
    ref: torch.Tensor,
    gen: torch.Generator,
    avoid: torch.Tensor | None = None,
    num_candidates: int = 32,
) -> torch.Tensor:
    """Sample a float64 unit vector orthogonal to ``ref`` of shape ``(B, dim)``.

    When ``avoid`` of shape ``(B, K, dim)`` is provided, chooses the candidate
    maximizing minimum Euclidean distance to ``avoid``.
    """
    batch_size, dim = ref.shape
    if dim < 2:
        return -ref

    cand = torch.randn(
        (batch_size, num_candidates, dim),
        generator=gen,
        dtype=torch.float64,
    )
    proj = (cand * ref.unsqueeze(1)).sum(dim=-1, keepdim=True) * ref.unsqueeze(1)
    cand = cand - proj
    norms = torch.linalg.vector_norm(cand, dim=-1, keepdim=True)
    # Deterministic fallback if a random projection happens to be near zero.
    fallback = torch.zeros_like(cand)
    fallback[..., 0] = 1.0
    fallback = fallback - (fallback * ref.unsqueeze(1)).sum(dim=-1, keepdim=True) * ref.unsqueeze(1)
    fb_norm = torch.linalg.vector_norm(fallback, dim=-1, keepdim=True)
    alt = torch.zeros_like(cand)
    alt[..., 1] = 1.0
    alt = alt - (alt * ref.unsqueeze(1)).sum(dim=-1, keepdim=True) * ref.unsqueeze(1)
    fallback = torch.where(fb_norm > 1e-6, fallback, alt)
    cand = torch.where(norms > 1e-6, cand, fallback)
    cand = _normalize_f64(cand)

    if avoid is None or avoid.shape[1] == 0:
        return cand[:, 0, :]

    # cand: (B, C, D), avoid: (B, K, D) -> dists: (B, C, K)
    dists = torch.cdist(cand, avoid)
    min_dists = dists.min(dim=-1).values  # (B, C)
    best_idx = min_dists.argmax(dim=-1)  # (B,)
    batch_idx = torch.arange(batch_size, device=cand.device)
    return cand[batch_idx, best_idx]


def _sample_dispersed_unit_vectors(
    batch_size: int,
    num_vectors: int,
    dim: int,
    gen: torch.Generator,
    num_candidates: int = 32,
) -> torch.Tensor:
    """Sample ``num_vectors`` well-separated unit vectors in ``R^dim`` (float64).

    The first ``min(num_vectors, dim)`` vectors are mutually orthonormal,
    guaranteeing exact numerical rank ``min(num_vectors, dim)``. Any remaining
    vectors are chosen via best-of-``num_candidates`` farthest-point sampling on
    the unit sphere ``S^{dim-1}``.
    """
    init_count = min(num_vectors, dim)
    q = _qr_orthonormal(batch_size, dim, init_count, gen)  # (B, dim, init_count)
    vecs = [q[:, :, i] for i in range(init_count)]

    batch_idx = torch.arange(batch_size)
    for _ in range(init_count, num_vectors):
        existing = torch.stack(vecs, dim=1)  # (B, k, dim)
        cand = _normalize_f64(
            torch.randn((batch_size, num_candidates, dim), generator=gen, dtype=torch.float64)
        )
        min_dists = torch.cdist(cand, existing).min(dim=-1).values  # (B, C)
        best_idx = min_dists.argmax(dim=-1)
        vecs.append(cand[batch_idx, best_idx])

    return torch.stack(vecs, dim=1)  # (B, num_vectors, dim)


@dataclass(frozen=True)
class ReactivationStream:
    """Single-condition streaming batch with evaluator-only metadata.

    Streaming policies must ONLY read ``keys``, ``values``, and ``valid_mask``
    (in causal prequential order). All other tensors are evaluator-only metadata.
    """

    keys: torch.Tensor
    values: torch.Tensor
    true_rules: torch.Tensor
    phase_ids: torch.Tensor
    transition_1: torch.Tensor
    transition_2: torch.Tensor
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

    def to(self, device: torch.device | str) -> ReactivationStream:
        return ReactivationStream(
            keys=self.keys.to(device),
            values=self.values.to(device),
            true_rules=self.true_rules.to(device),
            phase_ids=self.phase_ids.to(device),
            transition_1=self.transition_1.to(device),
            transition_2=self.transition_2.to(device),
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
class PairedReactivationBatch:
    """Paired four-condition batch (ABA, CBA, ABD, NO_SWITCH) plus fresh probes."""

    aba: ReactivationStream
    cba: ReactivationStream
    abd: ReactivationStream
    no_switch: ReactivationStream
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

    def to(self, device: torch.device | str) -> PairedReactivationBatch:
        return PairedReactivationBatch(
            aba=self.aba.to(device),
            cba=self.cba.to(device),
            abd=self.abd.to(device),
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
        )


@dataclass(frozen=True)
class MultiRegimeStream:
    """Multi-regime eviction stream with evaluator-only metadata.

    Streaming policies must ONLY read ``keys``, ``values``, and ``valid_mask``.
    """

    keys: torch.Tensor
    values: torch.Tensor
    true_rules: torch.Tensor
    phase_ids: torch.Tensor
    transition_times: torch.Tensor
    return_start: torch.Tensor
    total_len: torch.Tensor
    valid_mask: torch.Tensor
    rules: torch.Tensor
    control_rule: torch.Tensor
    subspace_basis: torch.Tensor | None
    query_a_keys: torch.Tensor
    query_a_targets: torch.Tensor

    @property
    def rule_a(self) -> torch.Tensor:
        """Initial target regime ``R_0`` of shape ``(B, key_dim)``."""
        return self.rules[:, 0, :]

    @property
    def transition_2(self) -> torch.Tensor:
        """Alias for ``return_start`` for uniform stream evaluation."""
        return self.return_start

    @property
    def clean_values(self) -> torch.Tensor:
        """Evaluator-only noiseless targets ``x_t^T theta_t`` of shape ``(B, T, 1)``."""
        clean = (self.keys * self.true_rules).sum(dim=-1, keepdim=True)
        return torch.where(self.valid_mask.unsqueeze(-1), clean, torch.zeros_like(clean))

    def to(self, device: torch.device | str) -> MultiRegimeStream:
        return MultiRegimeStream(
            keys=self.keys.to(device),
            values=self.values.to(device),
            true_rules=self.true_rules.to(device),
            phase_ids=self.phase_ids.to(device),
            transition_times=self.transition_times.to(device),
            return_start=self.return_start.to(device),
            total_len=self.total_len.to(device),
            valid_mask=self.valid_mask.to(device),
            rules=self.rules.to(device),
            control_rule=self.control_rule.to(device),
            subspace_basis=(
                None if self.subspace_basis is None else self.subspace_basis.to(device)
            ),
            query_a_keys=self.query_a_keys.to(device),
            query_a_targets=self.query_a_targets.to(device),
        )


@dataclass(frozen=True)
class MultiRegimeBatch:
    """Paired multi-regime eviction batch (return vs. fresh-C control)."""

    return_stream: MultiRegimeStream
    control_stream: MultiRegimeStream
    rules: torch.Tensor
    control_rule: torch.Tensor
    subspace_basis: torch.Tensor | None
    probe_a_keys: torch.Tensor
    probe_a_targets: torch.Tensor
    num_prior_regimes: int
    subspace_rank: int | None
    noise_std: float
    phase_len: int
    return_len: int

    def to(self, device: torch.device | str) -> MultiRegimeBatch:
        return MultiRegimeBatch(
            return_stream=self.return_stream.to(device),
            control_stream=self.control_stream.to(device),
            rules=self.rules.to(device),
            control_rule=self.control_rule.to(device),
            subspace_basis=(
                None if self.subspace_basis is None else self.subspace_basis.to(device)
            ),
            probe_a_keys=self.probe_a_keys.to(device),
            probe_a_targets=self.probe_a_targets.to(device),
            num_prior_regimes=self.num_prior_regimes,
            subspace_rank=self.subspace_rank,
            noise_std=self.noise_std,
            phase_len=self.phase_len,
            return_len=self.return_len,
        )


def generate_regime_reactivation(
    seed: int,
    batch_size: int,
    *,
    key_dim: int = 8,
    noise_std: float = 0.35,
    snr_delta_over_sigma: float = 1.0,
    phase1_range: tuple[int, int] = (20, 36),
    phase2_range: tuple[int, int] = (20, 36),
    phase3_len: int = 24,
    num_probes: int = 32,
) -> PairedReactivationBatch:
    """Generate paired ABA / CBA / ABD / NO_SWITCH streams with hidden transitions.

    Keys are standard Gaussian ``x_t ~ N(0, I_d)`` so every unit-norm linear
    rule has unit clean target variance ``Var(x_t^T theta) = 1``.

    Rules ``A, B, C`` are mutually orthonormal unit vectors. Novel rule ``D`` is
    constructed on the unit sphere orthogonal to ``B`` (and to ``C`` when
    ``key_dim >= 4``) at exact Euclidean distance
    ``delta = snr_delta_over_sigma * noise_std`` from ``A``:

        theta_D = (1 - delta^2 / 2) * theta_A + sqrt(delta^2 - delta^4 / 4) * u_perp

    Paired record sharing per history:
    - ``cba`` shares Phase 2 (``B``) and Phase 3 (``A``) keys, noise, and values
      identically with ``aba``, differing only in Phase 1 (``C`` vs. ``A``).
    - ``abd`` shares Phase 1 (``A``) and Phase 2 (``B``) keys, noise, and values
      identically with ``aba``, differing only in Phase 3 (``D`` vs. ``A``).
    - ``no_switch`` uses the same randomized phase lengths and keys under
      constant rule ``A`` with fresh Gaussian noise ``sigma = noise_std``.
    """
    p1_lo, p1_hi = int(phase1_range[0]), int(phase1_range[1])
    p2_lo, p2_hi = int(phase2_range[0]), int(phase2_range[1])
    if (
        batch_size < 1
        or key_dim < 3
        or phase3_len < 1
        or num_probes < 1
        or p1_lo < 1
        or p1_hi < p1_lo
        or p2_lo < 1
        or p2_hi < p2_lo
    ):
        raise ValueError(
            "Require positive batch_size, phase3_len, num_probes, valid phase ranges, "
            "and key_dim >= 3."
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
    sin_alpha = math.sqrt(max(0.0, delta * delta - 0.25 * (delta ** 4)))
    rule_d_f64 = cos_alpha * rule_a_f64 + sin_alpha * u_perp_f64

    rule_a = rule_a_f64.to(torch.float32)
    rule_b = rule_b_f64.to(torch.float32)
    rule_c = rule_c_f64.to(torch.float32)
    rule_d = rule_d_f64.to(torch.float32)

    # Randomize transition indices independently per history.
    phase1_len = torch.randint(p1_lo, p1_hi + 1, (batch_size,), generator=gen, dtype=torch.int64)
    phase2_len = torch.randint(p2_lo, p2_hi + 1, (batch_size,), generator=gen, dtype=torch.int64)
    transition_1 = phase1_len
    transition_2 = phase1_len + phase2_len
    total_len = transition_2 + int(phase3_len)
    max_len = int(total_len.max().item())

    t_grid = torch.arange(max_len, dtype=torch.int64).unsqueeze(0)  # (1, T_max)
    in_p1 = t_grid < transition_1.unsqueeze(1)
    in_p2 = (t_grid >= transition_1.unsqueeze(1)) & (t_grid < transition_2.unsqueeze(1))
    in_p3 = (t_grid >= transition_2.unsqueeze(1)) & (t_grid < total_len.unsqueeze(1))
    valid_mask = t_grid < total_len.unsqueeze(1)

    phase_ids = torch.full((batch_size, max_len), -1, dtype=torch.int64)
    phase_ids = torch.where(in_p1, torch.zeros_like(phase_ids), phase_ids)
    phase_ids = torch.where(in_p2, torch.ones_like(phase_ids), phase_ids)
    phase_ids = torch.where(in_p3, torch.full_like(phase_ids, 2), phase_ids)

    # Sample shared keys and noise across the padded horizon, then zero padded steps.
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
        noise: torch.Tensor,
    ) -> ReactivationStream:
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
        clean = (keys * true_rules).sum(dim=-1, keepdim=True)
        values = torch.where(
            valid_mask.unsqueeze(-1), clean + noise, torch.zeros_like(clean)
        )
        return ReactivationStream(
            keys=keys,
            values=values,
            true_rules=true_rules,
            phase_ids=phase_ids,
            transition_1=transition_1,
            transition_2=transition_2,
            query_a_keys=probe_keys,
            query_a_targets=probe_a_targets,
            rule_a=rule_a,
            rule_b=rule_b,
            rule_c=rule_c,
            rule_d=rule_d,
            valid_mask=valid_mask,
            total_len=total_len,
        )

    aba = _build_stream(rule_a, rule_b, rule_a, shared_noise)
    cba = _build_stream(rule_c, rule_b, rule_a, shared_noise)
    abd = _build_stream(rule_a, rule_b, rule_d, shared_noise)
    no_switch = _build_stream(rule_a, rule_a, rule_a, no_switch_noise)

    return PairedReactivationBatch(
        aba=aba,
        cba=cba,
        abd=abd,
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
    )


def generate_multi_regime_eviction(
    seed: int,
    batch_size: int,
    *,
    num_prior_regimes: int = 4,
    key_dim: int = 8,
    subspace_rank: int | None = None,
    noise_std: float = 0.35,
    phase_len: int = 24,
    return_len: int = 24,
    num_probes: int = 32,
) -> MultiRegimeBatch:
    """Generate paired ``M``-regime eviction streams (independent or shared subspace).

    Streams ``M = num_prior_regimes`` regimes ``R_0 (=A), R_1, ..., R_{M-1}``
    of length ``phase_len`` each, followed by a return phase of length
    ``return_len`` on ``R_0``. The paired ``control_stream`` replaces only
    Phase 0 (``R_0``) with a distinct control rule ``C`` while sharing all keys,
    noise, and subsequent phases (``R_1, ..., R_{M-1}, R_0``) identically.

    When ``subspace_rank=r`` is given, all rules ``R_0, ..., R_{M-1}`` and ``C``
    are unit-norm vectors lying strictly inside a per-history random orthonormal
    subspace ``U in R^{key_dim x r}`` (with exact numerical rank ``min(M, r)``).
    When ``subspace_rank=None``, rules span ``R^{key_dim}`` directly with rank
    ``min(M, key_dim)``.
    """
    if (
        batch_size < 1
        or num_prior_regimes < 2
        or key_dim < 2
        or phase_len < 1
        or return_len < 1
        or num_probes < 1
    ):
        raise ValueError(
            "Require batch_size >= 1, num_prior_regimes >= 2, key_dim >= 2, "
            "and positive phase_len, return_len, num_probes."
        )
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative.")
    if subspace_rank is not None and not (1 <= subspace_rank <= key_dim):
        raise ValueError(
            f"subspace_rank must be in [1, key_dim={key_dim}], got {subspace_rank}."
        )

    gen = _make_generator(seed)
    m = int(num_prior_regimes)

    if subspace_rank is None:
        subspace_basis: torch.Tensor | None = None
        if m + 1 <= key_dim:
            q = _qr_orthonormal(batch_size, key_dim, m + 1, gen)  # (B, d, M+1)
            rules_f64 = q[:, :, :m].transpose(1, 2)  # (B, M, d)
            control_f64 = q[:, :, m]  # (B, d)
        else:
            rules_f64 = _sample_dispersed_unit_vectors(batch_size, m, key_dim, gen)
            control_f64 = _sample_unit_orthogonal_to(
                rules_f64[:, 0, :], gen, avoid=rules_f64[:, 1:, :]
            )
    else:
        r = int(subspace_rank)
        basis_f64 = _qr_orthonormal(batch_size, key_dim, r, gen)  # (B, d, r)
        if m + 1 <= r:
            # First m+1 standard basis vectors in R^r are mutually orthonormal;
            # basis_f64 is already Haar-random, so U @ e_k are Haar orthonormal in col(U).
            coords = torch.eye(r, dtype=torch.float64).unsqueeze(0).expand(batch_size, -1, -1)
            rule_coords = coords[:, :m, :]  # (B, M, r)
            control_coord = coords[:, m, :]  # (B, r)
        else:
            rule_coords = _sample_dispersed_unit_vectors(batch_size, m, r, gen)  # (B, M, r)
            control_coord = _sample_unit_orthogonal_to(
                rule_coords[:, 0, :], gen, avoid=rule_coords[:, 1:, :]
            )
        rules_f64 = torch.einsum("bdr,bmr->bmd", basis_f64, rule_coords)
        control_f64 = torch.einsum("bdr,br->bd", basis_f64, control_coord)
        subspace_basis = basis_f64.to(torch.float32)

    rules = rules_f64.to(torch.float32)
    control_rule = control_f64.to(torch.float32)

    total_steps = m * int(phase_len) + int(return_len)
    keys = torch.randn((batch_size, total_steps, key_dim), generator=gen, dtype=torch.float32)
    noise = (
        torch.randn((batch_size, total_steps, 1), generator=gen, dtype=torch.float32)
        * float(noise_std)
    )
    valid_mask = torch.ones((batch_size, total_steps), dtype=torch.bool)
    total_len = torch.full((batch_size,), total_steps, dtype=torch.int64)

    transition_1d = torch.arange(1, m + 1, dtype=torch.int64) * int(phase_len)
    transition_times = transition_1d.unsqueeze(0).expand(batch_size, -1).clone()
    return_start = torch.full((batch_size,), m * int(phase_len), dtype=torch.int64)

    phase_ids_1d = torch.empty((total_steps,), dtype=torch.int64)
    for idx in range(m):
        start = idx * int(phase_len)
        phase_ids_1d[start : start + int(phase_len)] = idx
    phase_ids_1d[m * int(phase_len) :] = m
    phase_ids = phase_ids_1d.unsqueeze(0).expand(batch_size, -1).clone()

    # Build true_rules tensors for return_stream and control_stream.
    return_true_rules = torch.empty((batch_size, total_steps, key_dim), dtype=torch.float32)
    for idx in range(m):
        start = idx * int(phase_len)
        return_true_rules[:, start : start + int(phase_len), :] = (
            rules[:, idx, :].unsqueeze(1).expand(-1, int(phase_len), -1)
        )
    return_true_rules[:, m * int(phase_len) :, :] = (
        rules[:, 0, :].unsqueeze(1).expand(-1, int(return_len), -1)
    )

    control_true_rules = return_true_rules.clone()
    control_true_rules[:, : int(phase_len), :] = (
        control_rule.unsqueeze(1).expand(-1, int(phase_len), -1)
    )

    return_values = (keys * return_true_rules).sum(dim=-1, keepdim=True) + noise
    control_values = (keys * control_true_rules).sum(dim=-1, keepdim=True) + noise

    probe_a_keys = torch.randn(
        (batch_size, num_probes, key_dim), generator=gen, dtype=torch.float32
    )
    probe_a_targets = probe_a_keys @ rules[:, 0, :].unsqueeze(-1)

    return_stream = MultiRegimeStream(
        keys=keys,
        values=return_values,
        true_rules=return_true_rules,
        phase_ids=phase_ids,
        transition_times=transition_times,
        return_start=return_start,
        total_len=total_len,
        valid_mask=valid_mask,
        rules=rules,
        control_rule=control_rule,
        subspace_basis=subspace_basis,
        query_a_keys=probe_a_keys,
        query_a_targets=probe_a_targets,
    )
    control_stream = MultiRegimeStream(
        keys=keys,
        values=control_values,
        true_rules=control_true_rules,
        phase_ids=phase_ids,
        transition_times=transition_times,
        return_start=return_start,
        total_len=total_len,
        valid_mask=valid_mask,
        rules=rules,
        control_rule=control_rule,
        subspace_basis=subspace_basis,
        query_a_keys=probe_a_keys,
        query_a_targets=probe_a_targets,
    )

    return MultiRegimeBatch(
        return_stream=return_stream,
        control_stream=control_stream,
        rules=rules,
        control_rule=control_rule,
        subspace_basis=subspace_basis,
        probe_a_keys=probe_a_keys,
        probe_a_targets=probe_a_targets,
        num_prior_regimes=m,
        subspace_rank=subspace_rank,
        noise_std=float(noise_std),
        phase_len=int(phase_len),
        return_len=int(return_len),
    )
