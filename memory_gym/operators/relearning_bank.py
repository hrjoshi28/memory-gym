"""Relearning-Cost & Compression-Fair Regime Memory Policies with Lineage Controls.

Implements:
1. Strict Compression Baselines (Review 1) with ``uint8`` slot validity flags
   and exact physical byte accounting verified via ``untyped_storage().nbytes() // B``:
   - ``PackedIndependentBank``: Active packed RLS (188 B at d=8) + K FP32 slots
     (45 B/slot = 32 B weights + 1 B uint8 valid + 12 B fp32 meta) -> 413 B at K=5!
   - ``FP16IndependentBank``: Active packed RLS (188 B at d=8) + K physical
     ``torch.float16`` slots (29 B/slot = 16 B fp16 weights + 1 B uint8 valid +
     12 B fp32 meta) -> 333 B at K=5, 420 B at K=8! Upcasts to FP32 only in scratch.
   - ``RankOnlySubspaceBank``: Online shared orthonormal basis ``U`` (or fixed
     canonical shared coords) + compact ``r``-dim FP32/FP16 coords + ``uint8`` flags.
   - ``HybridFullResidualBank``: Shared basis + ``K`` shared-coordinate slots +
     ``F`` reserved full-vector residual slots for rules with largest projection error.

2. Relearning-Cost-Aware Residual Allocator & Controls (Review 2):
   - ``StructuredResidualBank``: Unified active RLS learner & causal/supplied-ID
     router parameterized by ``allocation_policy``:
       * ``"relearning_cost"``: scores residual coords by analytical marginal
         relearning value ``Delta V_j(H)`` (optionally rule-conditioned on
         ``|eps_j|^2`` or prior-only ``"relearning_cost_prior"``).
       * ``"relearning_cost_online"``: estimates ``lambda_hat_j`` online via EMA
         of the empirical second moment ``x_{t,j}^2`` over the first ``H`` steps
         after previous detected switches/returns (honestly charging ``4*(d-r)`` B).
       * ``"energy_only"``: keeps top ``m_res`` residual coords by ``|eps_j|^2``.
       * ``"store_g1"`` / ``"store_g2"``: explicit fixed-group reversal witnesses.
       * ``"rank_only"``: drops all private residuals (``m_res = 0``).
     Honestly charges ``uint8`` coordinate index bytes whenever ``0 < m_res < d - r``.

3. Evaluator-Only Lineage Tracking, Forked-State 3-Step Oracle & Fair Routers (Review 1):
   - Evaluator-only ``slot_lineage (B, K)`` (never exposed to causal policies,
     never included in persistent state or byte count).
   - ``run_forked_phase_controls``: snapshots exact causal state at ``t_switch``
     and branches 5 identical-state forks: ``ordinary``, ``t2_hint_only``,
     ``t2_plus_true_slot``, ``erase_true_slot``, and ``erase_unrelated_slot``.
   - Fair routers on identical forked states:
     ``ValidationTunedLLRGate`` (2 params), ``LogisticBankRouter`` (27 params, 108 B),
     and ``MLPBankRouter`` (195 params, 780 B), plus ``train_bank_router`` and
     ``evaluate_routers_on_forked_states``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from memory_gym.operators.regime_bank import (
    ROUTER_NUM_FEATURES,
    _CovarianceRLSMixin,
    _EPS,
    _LOG_MIN_VAR,
    _cov_floats,
    _resolve_cov_mode,
    state_storage_bytes,
)
from memory_gym.tasks.relearning_cost import analytical_marginal_relearning_value

_EMPTY_OWNER = 255


def _resolve_coord_dtype(coord_dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(coord_dtype, torch.dtype):
        if coord_dtype not in (torch.float32, torch.float16):
            raise ValueError(f"coord_dtype must be float32 or float16, got {coord_dtype}")
        return coord_dtype
    s = str(coord_dtype).lower()
    if s in ("fp32", "float32", "f32"):
        return torch.float32
    if s in ("fp16", "float16", "f16"):
        return torch.float16
    raise ValueError(f"Unsupported coord_dtype: {coord_dtype!r}")


# ---------------------------------------------------------------------------
# Unified Result Containers
# ---------------------------------------------------------------------------


@dataclass
class RelearningStreamResult:
    """Strictly prequential rollout outputs and evaluator-only lineage metadata."""

    predictions: torch.Tensor  # (B, T, 1) pre-reveal y_hat_t
    final_state: Dict[str, torch.Tensor]
    persistent_bytes: int
    switch_events: torch.Tensor  # (B, T) bool
    reactivate_events: torch.Tensor  # (B, T) bool
    spawn_events: torch.Tensor  # (B, T) bool
    park_events: torch.Tensor  # (B, T) bool
    active_slot_ids: torch.Tensor  # (B, T) int64
    slot_lineage: Optional[torch.Tensor] = None  # (B, K) int64 evaluator-only
    w_active_history: Optional[torch.Tensor] = None  # (B, T, d) float32 pre-reveal
    router_features: Optional[torch.Tensor] = None  # (B, T, 8) float32
    erased_slot_a_mask: Optional[torch.Tensor] = None  # (B,) bool
    oracle_matched_a_mask: Optional[torch.Tensor] = None  # (B,) bool


@dataclass
class ForkedPhaseControlsResult:
    """Five identical-prefix causal/oracle/erasure forks branched at ``t_switch``."""

    ordinary: RelearningStreamResult
    t2_hint_only: RelearningStreamResult
    t2_plus_true_slot: RelearningStreamResult
    erase_true_slot: RelearningStreamResult
    erase_unrelated_slot: RelearningStreamResult
    switch_steps: torch.Tensor  # (B,) int64
    target_regime_ids: torch.Tensor  # (B,) int64
    lineage_retained_mask: torch.Tensor  # (B,) bool
    erased_true_mask: torch.Tensor  # (B,) bool
    erased_unrelated_mask: torch.Tensor  # (B,) bool
    pre_switch_slot_lineage: torch.Tensor  # (B, K) int64


# ---------------------------------------------------------------------------
# Evaluator-only regime lineage inference helper
# ---------------------------------------------------------------------------


def infer_stream_regime_ids(stream: Any) -> Optional[torch.Tensor]:
    """Return evaluator-only ``regime_ids (B, T)`` int64 for any stream type.

    Uses ``stream.regime_ids`` directly when available (``ABDAStream`` and
    ``RelearningReversalStream``). For legacy ``ReactivationStream`` or
    ``MultiRegimeStream`` lacking ``regime_ids``, infers exact integer IDs by
    matching ``true_rules`` against the stream's candidate rule tensors.
    Never called inside any causal policy ``step()``.
    """
    existing = getattr(stream, "regime_ids", None)
    if existing is not None:
        return existing.to(torch.int64)

    true_rules = getattr(stream, "true_rules", None)
    valid_mask = getattr(stream, "valid_mask", None)
    if true_rules is None or valid_mask is None:
        return None

    B, T, _ = true_rules.shape
    device = true_rules.device
    out = torch.full((B, T), -1, device=device, dtype=torch.int64)

    # MultiRegimeStream: rules (B, M, d) + control_rule (B, d)
    if hasattr(stream, "rules") and stream.rules is not None:
        rules = stream.rules  # (B, M, d)
        M = rules.shape[1]
        if hasattr(stream, "control_rule") and stream.control_rule is not None:
            cand = torch.cat([rules, stream.control_rule.unsqueeze(1)], dim=1)  # (B, M+1, d)
        else:
            cand = rules
        # (B, T, 1, d) vs (B, 1, C, d)
        dists = torch.linalg.vector_norm(
            true_rules.unsqueeze(2) - cand.unsqueeze(1), dim=-1
        )  # (B, T, C)
        min_d, idx = dists.min(dim=-1)
        matched = valid_mask & (min_d < 1e-3)
        out = torch.where(matched, idx, out)
        return out

    # ReactivationStream: rule_a=0, rule_b=1, rule_c=2, rule_d=3
    if all(hasattr(stream, attr) for attr in ("rule_a", "rule_b", "rule_c", "rule_d")):
        cand = torch.stack(
            [stream.rule_a, stream.rule_b, stream.rule_c, stream.rule_d], dim=1
        )  # (B, 4, d)
        dists = torch.linalg.vector_norm(
            true_rules.unsqueeze(2) - cand.unsqueeze(1), dim=-1
        )
        min_d, idx = dists.min(dim=-1)
        matched = valid_mask & (min_d < 1e-3)
        out = torch.where(matched, idx, out)
        return out

    return None


class _EvaluatorLineageTracker:
    """Strictly evaluator-side slot lineage tracker (NEVER exposed to policies).

    Tracks the majority true regime ID observed during each active segment so
    that when a mature ``w_active`` is parked after a short detection lag (1-3
    steps into the next regime), its slot lineage records the outgoing regime
    that actually trained ``w_active``, never the incoming regime.
    """

    def __init__(
        self,
        batch_size: int,
        num_slots: int,
        max_regime_id: int,
        device: torch.device | str,
    ) -> None:
        self.batch_size = int(batch_size)
        self.num_slots = int(num_slots)
        self.num_classes = max(int(max_regime_id) + 1, 1)
        self.device = torch.device(device)
        self.slot_lineage = torch.full(
            (self.batch_size, self.num_slots), -1, device=self.device, dtype=torch.int64
        )
        self.active_counts = torch.zeros(
            (self.batch_size, self.num_classes), device=self.device, dtype=torch.int64
        )

    def clone(self) -> _EvaluatorLineageTracker:
        other = _EvaluatorLineageTracker(
            self.batch_size, self.num_slots, self.num_classes - 1, self.device
        )
        other.slot_lineage = self.slot_lineage.clone()
        other.active_counts = self.active_counts.clone()
        return other

    def active_majority_regime(self, fallback_rid: torch.Tensor) -> torch.Tensor:
        """Return majority true regime ID of the current active fit before step ``t``."""
        total = self.active_counts.sum(dim=-1)
        maj = self.active_counts.argmax(dim=-1)
        return torch.where(total > 0, maj, fallback_rid)

    def record_park(
        self,
        park_wrote: torch.Tensor,
        park_slot_idx: torch.Tensor,
        parked_regime_ids: torch.Tensor,
    ) -> None:
        """Update ``slot_lineage`` ONLY where a slot's stored vector was written."""
        if self.num_slots == 0 or not bool(park_wrote.any().item()):
            return
        oh = F.one_hot(
            park_slot_idx.clamp(min=0, max=self.num_slots - 1), num_classes=self.num_slots
        ).to(torch.bool)
        write_mask = oh & park_wrote.unsqueeze(-1)
        self.slot_lineage = torch.where(
            write_mask,
            parked_regime_ids.unsqueeze(-1).expand(-1, self.num_slots),
            self.slot_lineage,
        )

    def erase_slots(self, erase_mask: torch.Tensor) -> None:
        """Set ``slot_lineage = -1`` for erased slots."""
        if self.num_slots == 0 or not bool(erase_mask.any().item()):
            return
        self.slot_lineage = torch.where(
            erase_mask, torch.full_like(self.slot_lineage, -1), self.slot_lineage
        )

    def reset_active_counts(self, reset_mask: torch.Tensor) -> None:
        if not bool(reset_mask.any().item()):
            return
        self.active_counts = torch.where(
            reset_mask.unsqueeze(-1), torch.zeros_like(self.active_counts), self.active_counts
        )

    def observe_step(
        self,
        rid_t: torch.Tensor,
        valid_t: torch.Tensor,
        switched_t: torch.Tensor,
    ) -> None:
        """Update active-segment regime counts after step ``t``."""
        self.reset_active_counts(switched_t & valid_t)
        obs_valid = valid_t & (rid_t >= 0) & (rid_t < self.num_classes)
        if bool(obs_valid.any().item()):
            oh = F.one_hot(
                rid_t.clamp(min=0, max=self.num_classes - 1), num_classes=self.num_classes
            ).to(torch.int64)
            self.active_counts = self.active_counts + oh * obs_valid.to(torch.int64).unsqueeze(-1)


# ---------------------------------------------------------------------------
# Fair Router Comparators (Review 1)
# ---------------------------------------------------------------------------


class LogisticBankRouter(nn.Module):
    """Single linear layer router over ``{stay_active, reactivate_best_slot, spawn_new}``.

    At ``num_features=8``: exactly ``8 * 3 + 3 = 27`` parameters (``108 B`` static FP32).
    """

    def __init__(self, num_features: int = ROUTER_NUM_FEATURES) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features must be >= 1, got {num_features}")
        self.num_features = int(num_features)
        self.linear = nn.Linear(self.num_features, 3)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def static_bytes(self) -> int:
        return self.count_parameters() * 4

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)

    def predict_probs(
        self,
        features: torch.Tensor,
        has_valid_slot: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        logits = self.forward(features) / max(float(temperature), 1e-4)
        if has_valid_slot is not None:
            mask = torch.zeros_like(logits)
            mask[..., 1] = torch.where(has_valid_slot, 0.0, -1e9)
            logits = logits + mask
        return F.softmax(logits, dim=-1)


class MLPBankRouter(nn.Module):
    """Compact 2-layer MLP router over ``{stay_active, reactivate_best_slot, spawn_new}``.

    At ``num_features=8, hidden_dim=16``: exactly ``8*16 + 16 + 16*3 + 3 = 195``
    parameters (``780 B`` static FP32).
    """

    def __init__(self, num_features: int = ROUTER_NUM_FEATURES, hidden_dim: int = 16) -> None:
        super().__init__()
        if num_features < 1 or hidden_dim < 1:
            raise ValueError(
                f"num_features and hidden_dim must be >= 1, got {num_features}, {hidden_dim}"
            )
        self.num_features = int(num_features)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.num_features, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 3),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def static_bytes(self) -> int:
        return self.count_parameters() * 4

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)

    def predict_probs(
        self,
        features: torch.Tensor,
        has_valid_slot: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        logits = self.forward(features) / max(float(temperature), 1e-4)
        if has_valid_slot is not None:
            mask = torch.zeros_like(logits)
            mask[..., 1] = torch.where(has_valid_slot, 0.0, -1e9)
            logits = logits + mask
        return F.softmax(logits, dim=-1)


class ValidationTunedLLRGate:
    """2-parameter analytical LLR routing gate tuned on validation rollouts.

    Holds exactly 2 scalar parameters: ``(switch_threshold, reactivate_margin)``
    (``8 B`` static FP32). Plugs directly into any bank's ``router`` slot or
    can be tuned via ``ValidationTunedLLRGate.tune(...)``.
    """

    def __init__(
        self,
        switch_threshold: float = 6.0,
        reactivate_margin: float = 2.5,
    ) -> None:
        self.switch_threshold = float(switch_threshold)
        self.reactivate_margin = float(reactivate_margin)

    def count_parameters(self) -> int:
        return 2

    @property
    def static_bytes(self) -> int:
        return 8

    def to(self, device: torch.device | str) -> ValidationTunedLLRGate:
        return self

    def eval(self) -> ValidationTunedLLRGate:
        return self

    @classmethod
    def tune(
        cls,
        policy_factory: Callable[[float, float], Any],
        val_batches: Sequence[Any],
        score_fn: Callable[[Any, Any], float],
        *,
        switch_grid: Sequence[float] = (3.5, 4.5, 5.5, 6.0, 7.5, 9.0),
        margin_grid: Sequence[float] = (1.0, 1.5, 2.0, 2.5, 3.5, 4.5),
    ) -> Tuple[ValidationTunedLLRGate, float, list[dict[str, float]]]:
        """Grid-search ``(switch_threshold, reactivate_margin)`` minimizing ``score_fn``."""
        best_score = float("inf")
        best_sw = float(switch_grid[0])
        best_rm = float(margin_grid[0])
        records: list[dict[str, float]] = []

        for sw in switch_grid:
            for rm in margin_grid:
                pol = policy_factory(float(sw), float(rm))
                losses = [float(score_fn(pol, batch)) for batch in val_batches]
                mean_score = sum(losses) / max(len(losses), 1)
                records.append(
                    {
                        "switch_threshold": float(sw),
                        "reactivate_margin": float(rm),
                        "val_score": mean_score,
                    }
                )
                if mean_score < best_score:
                    best_score = mean_score
                    best_sw = float(sw)
                    best_rm = float(rm)

        return cls(switch_threshold=best_sw, reactivate_margin=best_rm), best_score, records


def train_bank_router(
    router: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    epochs: int = 250,
    lr: float = 3e-2,
    weight_decay: float = 1e-4,
    class_weights: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Train ``LogisticBankRouter`` or ``MLPBankRouter`` identically on 8-feature data.

    Uses full-batch AdamW in FP32 (CPU or MPS safe) with deterministic parameter
    initialization via a local CPU generator.
    """
    device = features.device
    x = features.detach().to(dtype=torch.float32)
    y = targets.detach().to(dtype=torch.long)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError(
            f"Expected features (N, F) and targets (N,), got {tuple(x.shape)} and {tuple(y.shape)}"
        )

    # Deterministic initialization independent of global RNG
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for m in router.modules():
            if isinstance(m, nn.Linear):
                bound = 1.0 / (m.in_features ** 0.5)
                w = torch.empty(m.weight.shape, dtype=torch.float32).uniform_(-bound, bound, generator=gen)
                b = torch.zeros(m.bias.shape, dtype=torch.float32)
                m.weight.copy_(w.to(device=device))
                m.bias.copy_(b.to(device=device))

    router.to(device)
    router.train()
    cw = None if class_weights is None else class_weights.to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(router.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    final_loss = 0.0
    for _ in range(int(epochs)):
        opt.zero_grad(set_to_none=True)
        logits = router(x)
        loss = F.cross_entropy(logits, y, weight=cw)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    router.eval()
    with torch.no_grad():
        preds = router(x).argmax(dim=-1)
        acc = float((preds == y).to(torch.float32).mean().item())
    return {"final_loss": final_loss, "train_acc": acc}


# ---------------------------------------------------------------------------
# Base Packed Dormant Bank (Shared RLS, Causal Detector, Lineage, Supplied-ID)
# ---------------------------------------------------------------------------


class _BasePackedDormantBank(_CovarianceRLSMixin):
    """Shared active packed RLS + ``uint8``-flagged dormant bank engine.

    All subclasses share the EXACT SAME active RLS learner, Huber surprise
    gating, prequential Gaussian log-likelihood detector, router interface,
    and supplied-regime-identity / forked-control hooks, differing ONLY in
    how dormant slot representations are stored and reconstructed.

    Common persistent tensors per history:
    - ``w_active``: ``(B, d)`` float32 -> ``4*d`` B
    - ``P_active``: ``(B, cov_floats)`` float32 -> ``4*cov_floats`` B
    - ``active_meta``: ``(B, 3)`` float32 ``[run_len, new_evidence, active_slot_id]`` -> ``12`` B
    - ``slot_valid``: ``(B, K)`` ``uint8`` -> ``1*K`` B
    - ``slot_meta``: ``(B, K, 3)`` float32 ``[lru_age, slot_evidence, obs_count]`` -> ``12*K`` B
    """

    def __init__(
        self,
        key_dim: int,
        num_slots: int = 5,
        mode: str = "prior_shrinkage",
        ridge: float = 1e-2,
        prior_strength: float = 1.5,
        noise_std: float = 0.35,
        switch_threshold: float = 6.0,
        reactivate_margin: float = 2.5,
        packed_cov: bool = True,
        readonly_dormant: bool = True,
        *,
        cov_mode: Optional[str] = None,
        evidence_decay: float = 0.75,
        min_park_run_len: int = 8,
        dedup_threshold: float = 0.15,
        hard_switch_prior_strength: float = 50.0,
        oracle_match_tol: float = 0.45,
        router: Optional[Any] = None,
        router_temp: float = 1.0,
        exact_bayes_prior: bool = False,
        prior_vars: Optional[Sequence[float] | torch.Tensor] = None,
    ) -> None:
        if key_dim < 1:
            raise ValueError(f"key_dim must be >= 1, got {key_dim}")
        if num_slots < 0:
            raise ValueError(f"num_slots must be >= 0, got {num_slots}")
        if mode not in ("prior_shrinkage", "hard_switch"):
            raise ValueError(f"mode must be 'prior_shrinkage' or 'hard_switch', got {mode!r}")
        if float(ridge) <= 0.0 or float(prior_strength) <= 0.0:
            raise ValueError("ridge and prior_strength must be > 0")
        if float(noise_std) < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        if not (0.0 < float(evidence_decay) <= 1.0):
            raise ValueError(f"evidence_decay must be in (0, 1], got {evidence_decay}")

        self.key_dim = int(key_dim)
        self.num_slots = int(num_slots)
        self.mode = mode
        self.ridge = float(ridge)
        self.prior_strength = float(prior_strength)
        self.noise_std = float(noise_std)
        self.sigma2 = max(self.noise_std * self.noise_std, _LOG_MIN_VAR)
        self.switch_threshold = float(switch_threshold)
        self.reactivate_margin = float(reactivate_margin)
        self.cov_mode = _resolve_cov_mode(packed_cov, cov_mode)
        self.packed_cov = self.cov_mode == "packed"
        self.readonly_dormant = bool(readonly_dormant)
        self.evidence_decay = float(evidence_decay)
        self.min_park_run_len = int(min_park_run_len)
        self.dedup_threshold = float(dedup_threshold)
        self.hard_switch_prior_strength = float(hard_switch_prior_strength)
        self.oracle_match_tol = float(oracle_match_tol)
        self.router = router
        self.router_temp = float(router_temp)
        self.exact_bayes_prior = bool(exact_bayes_prior)

        if prior_vars is None:
            self._prior_vars_cpu = torch.full(
                (self.key_dim,), 1.0 / float(self.key_dim), dtype=torch.float32
            )
        else:
            pv = (
                prior_vars.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
                if isinstance(prior_vars, torch.Tensor)
                else torch.tensor(list(prior_vars), dtype=torch.float32).reshape(-1)
            )
            if pv.numel() != self.key_dim:
                raise ValueError(f"prior_vars length ({pv.numel()}) != key_dim ({self.key_dim})")
            self._prior_vars_cpu = pv.clamp(min=1e-6)

        self._init_sym_cache(self.key_dim)

    @property
    def active_bytes(self) -> int:
        return (self.key_dim + _cov_floats(self.key_dim, self.cov_mode) + 3) * 4

    @property
    def persistent_bytes(self) -> int:
        raise NotImplementedError

    def _reactivation_precision(self) -> float:
        return (
            self.prior_strength
            if self.mode == "prior_shrinkage"
            else self.hard_switch_prior_strength
        )

    def _init_P_from_diag(
        self, diag_vals: torch.Tensor
    ) -> torch.Tensor:
        """Convert per-history diagonal covariance ``(B, d)`` into ``cov_mode`` storage."""
        B, d = diag_vals.shape
        if self.cov_mode == "packed":
            P_dense = torch.diag_embed(diag_vals)
            return self._pack_sym(P_dense)
        if self.cov_mode == "dense":
            return torch.diag_embed(diag_vals).contiguous()
        if self.cov_mode == "diag":
            return diag_vals.contiguous()
        # scalar
        return diag_vals.mean(dim=-1, keepdim=True).contiguous()

    def _init_P_cold(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not self.exact_bayes_prior:
            return self._init_P(batch_size, self.ridge, device=device, dtype=dtype)
        tau = self._prior_vars_cpu.to(device=device, dtype=dtype)
        diag_vals = (tau / self.sigma2).unsqueeze(0).expand(batch_size, -1).contiguous()
        return self._init_P_from_diag(diag_vals)

    def _slot_stored_mask(
        self, state: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Optional ``(B, K, d)`` bool mask of coordinates explicitly stored per slot."""
        return None

    def _init_P_reactivate(
        self,
        state: Dict[str, torch.Tensor],
        slot_idx: torch.Tensor,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build initial ``P_active`` upon reactivating dormant slot ``slot_idx (B,)``."""
        B = slot_idx.shape[0]
        if not self.exact_bayes_prior or self.num_slots == 0:
            return self._init_P(
                B, self._reactivation_precision(), device=device, dtype=dtype
            )
        tau = self._prior_vars_cpu.to(device=device, dtype=dtype).unsqueeze(0)  # (1, d)
        batch_idx = torch.arange(B, device=device)
        clamped = slot_idx.clamp(min=0, max=max(self.num_slots - 1, 0))
        obs = state["slot_meta"][batch_idx, clamped, 2].clamp(min=1.0).unsqueeze(-1)  # (B, 1)
        # Exact posterior error variance after `obs` isotropic samples:
        # tau_mem = tau / (1 + tau * obs / sigma^2) => tau_mem / sigma^2 = 1 / (sigma^2 / tau + obs)
        diag_stored = 1.0 / (self.sigma2 / tau + obs)  # (B, d)
        diag_prior = (tau / self.sigma2).expand(B, -1)  # (B, d)
        stored_mask = self._slot_stored_mask(state)
        if stored_mask is not None:
            mask_sel = stored_mask[batch_idx, clamped]  # (B, d)
            diag_vals = torch.where(mask_sel, diag_stored, diag_prior)
        else:
            diag_vals = diag_stored
        return self._init_P_from_diag(diag_vals)

    def _slot_predictive_variance(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        x_norm2: torch.Tensor,
        v_new: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-slot prequential predictive variance ``(B, K)``."""
        slot_obs = state["slot_meta"][:, :, 2].clamp(min=1.0)  # (B, K)
        stored_mask = self._slot_stored_mask(state)
        if stored_mask is None:
            v_slot_raw = self.sigma2 * (1.0 + x_norm2.unsqueeze(-1) / slot_obs)
            return torch.minimum(v_slot_raw, v_new.unsqueeze(-1)).clamp(min=_LOG_MIN_VAR)

        # Calibrated variance accounting for dropped (unstored) coordinates!
        tau = self._prior_vars_cpu.to(device=x.device, dtype=x.dtype).view(1, 1, -1)  # (1, 1, d)
        tau_mem = tau / (1.0 + tau * slot_obs.unsqueeze(-1) / self.sigma2)  # (B, K, d)
        tau_eff = torch.where(stored_mask, tau_mem, tau.expand_as(tau_mem))  # (B, K, d)
        x_sq = (x * x).unsqueeze(1)  # (B, 1, d)
        v_slot = self.sigma2 + (x_sq * tau_eff).sum(dim=-1)  # (B, K)
        return v_slot.clamp(min=_LOG_MIN_VAR)

    def _init_active_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> Dict[str, torch.Tensor]:
        w_active = torch.zeros((batch_size, self.key_dim), device=device, dtype=dtype)
        P_active = self._init_P_cold(batch_size, device=device, dtype=dtype)
        active_meta = torch.zeros((batch_size, 3), device=device, dtype=dtype)
        active_meta[:, 2] = -1.0  # unlinked active_slot_id
        slot_valid = torch.zeros((batch_size, self.num_slots), device=device, dtype=torch.uint8)
        slot_meta = torch.zeros((batch_size, self.num_slots, 3), device=device, dtype=dtype)
        return {
            "w_active": w_active,
            "P_active": P_active,
            "active_meta": active_meta,
            "slot_valid": slot_valid,
            "slot_meta": slot_meta,
        }

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return dormant slot rule vectors of shape ``(B, K, d)`` in FP32 scratch."""
        raise NotImplementedError

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Park ``w_to_park`` into dormant bank.

        Returns ``(new_state, target_idx (B,) int64, write_flag (B,) bool)``.
        """
        raise NotImplementedError

    def _writeback_active_slot(
        self,
        state: Dict[str, torch.Tensor],
        w_upd: torch.Tensor,
        slot_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return state

    def _erase_slot_mask(
        self,
        state: Dict[str, torch.Tensor],
        erase_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Zero out slots specified by ``erase_mask (B, K) bool`` in-place on cloned state."""
        raise NotImplementedError

    def _after_step_hook(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        valid: Optional[torch.Tensor],
        do_switch: torch.Tensor,
        do_reactivate: torch.Tensor,
        run_len_next: torch.Tensor,
        active_sid_next: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Optional subclass hook (e.g., online return-covariance EMA update)."""
        return state

    def _clone_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in state.items()}

    def _select_park_slot(
        self,
        slot_w_recon: torch.Tensor,
        slot_valid_bool: torch.Tensor,
        lru_age: torch.Tensor,
        w_to_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Shared deduplication + empty-first + LRU target slot selection."""
        K = slot_valid_bool.shape[1]
        dists = torch.linalg.vector_norm(slot_w_recon - w_to_park.unsqueeze(1), dim=-1)
        masked_dists = torch.where(slot_valid_bool, dists, torch.full_like(dists, float("inf")))
        min_dist, dup_idx = masked_dists.min(dim=-1)
        is_dup = slot_valid_bool.any(dim=-1) & (min_dist < self.dedup_threshold)

        empty = ~slot_valid_bool
        if protected_slot is not None and K > 1:
            prot_mask = F.one_hot(
                protected_slot.clamp(min=0, max=K - 1), num_classes=K
            ).to(torch.bool)
            prot_mask = prot_mask & (protected_slot >= 0).unsqueeze(-1)
            can_empty = empty & (~prot_mask)
            has_empty = can_empty.any(dim=-1)
            empty_idx = can_empty.to(torch.int64).argmax(dim=-1)
            lru_scores = torch.where(prot_mask, torch.full_like(lru_age, -1e9), lru_age)
        else:
            has_empty = empty.any(dim=-1)
            empty_idx = empty.to(torch.int64).argmax(dim=-1)
            lru_scores = lru_age

        lru_idx = lru_scores.argmax(dim=-1)
        insert_idx = torch.where(has_empty, empty_idx, lru_idx)
        target_idx = torch.where(is_dup, dup_idx, insert_idx)
        return target_idx, is_dup

    def _update_slot_flags_and_meta(
        self,
        slot_valid: torch.Tensor,
        slot_meta: torch.Tensor,
        target_idx: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        is_dup: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update ``slot_valid (uint8)`` and ``slot_meta [lru, ev, obs]`` on park."""
        K = slot_valid.shape[1]
        oh = F.one_hot(target_idx, num_classes=K).to(torch.bool)
        park_mask = oh & do_park.unsqueeze(-1)
        new_insert_mask = oh & (do_park & (~is_dup)).unsqueeze(-1)
        write_mask = oh & write_flag.unsqueeze(-1)

        ones_u8 = torch.ones_like(slot_valid)
        valid_new = torch.where(park_mask, ones_u8, slot_valid)
        lru_new = torch.where(park_mask, torch.zeros_like(slot_meta[:, :, 0]), slot_meta[:, :, 0])
        ev_new = torch.where(
            new_insert_mask, torch.zeros_like(slot_meta[:, :, 1]), slot_meta[:, :, 1]
        )
        obs_new = torch.where(
            write_mask,
            obs_count.unsqueeze(1).expand(-1, K),
            slot_meta[:, :, 2],
        )
        meta_new = torch.stack([lru_new, ev_new, obs_new], dim=-1)
        return valid_new.contiguous(), meta_new.contiguous()

    def predict(self, state: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        return (state["w_active"] * x).sum(dim=-1, keepdim=True)

    def predict_batch(
        self, state: Dict[str, torch.Tensor], probe_keys: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("bpd,bd->bp", probe_keys, state["w_active"]).unsqueeze(-1)

    def probe_dormant_slot_a(
        self,
        state: Dict[str, torch.Tensor],
        probe_keys: torch.Tensor,
        rule_a: torch.Tensor,
        tol: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Legacy distance-based dormant probe (kept for backwards compatibility)."""
        match_tol = self.oracle_match_tol if tol is None else float(tol)
        B = rule_a.shape[0]
        if self.num_slots == 0:
            preds = self.predict_batch(state, probe_keys)
            dist = torch.linalg.vector_norm(state["w_active"] - rule_a, dim=-1)
            return preds, dist, torch.zeros((B,), device=rule_a.device, dtype=torch.bool)

        slot_w = self._reconstruct_slots(state)
        slot_valid = state["slot_valid"] > 0
        dists = torch.linalg.vector_norm(slot_w - rule_a.unsqueeze(1), dim=-1)
        masked_dists = torch.where(slot_valid, dists, torch.full_like(dists, float("inf")))
        min_dist, best_idx = masked_dists.min(dim=-1)
        has_valid = slot_valid.any(dim=-1)

        batch_idx = torch.arange(B, device=rule_a.device)
        best_w = slot_w[batch_idx, best_idx]
        eval_w = torch.where(has_valid.unsqueeze(-1), best_w, state["w_active"])
        preds = torch.einsum("bpd,bd->bp", probe_keys, eval_w).unsqueeze(-1)
        active_dist = torch.linalg.vector_norm(state["w_active"] - rule_a, dim=-1)
        final_dist = torch.where(has_valid, min_dist, active_dist)
        retained = has_valid & (min_dist <= match_tol)
        return preds, final_dist, retained

    def probe_dormant_slot_by_lineage(
        self,
        state: Dict[str, torch.Tensor],
        slot_lineage: torch.Tensor,
        probe_keys: torch.Tensor,
        target_rule: torch.Tensor,
        target_regime_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact evaluator-only lineage probe (immune to near-novel ``D`` confusion)."""
        B = target_rule.shape[0]
        device = target_rule.device
        if self.num_slots == 0:
            preds = self.predict_batch(state, probe_keys)
            dist = torch.linalg.vector_norm(state["w_active"] - target_rule, dim=-1)
            return preds, dist, torch.zeros((B,), device=device, dtype=torch.bool)

        slot_w = self._reconstruct_slots(state)  # (B, K, d)
        slot_valid = state["slot_valid"] > 0
        match = slot_valid & (slot_lineage == target_regime_id.unsqueeze(-1))
        retained = match.any(dim=-1)

        # Pick most recent (smallest lru_age) among matching slots
        lru = state["slot_meta"][:, :, 0]
        scores = torch.where(match, -lru, torch.full_like(lru, -1e9))
        best_idx = scores.argmax(dim=-1)
        batch_idx = torch.arange(B, device=device)
        best_w = slot_w[batch_idx, best_idx]

        eval_w = torch.where(retained.unsqueeze(-1), best_w, state["w_active"])
        preds = torch.einsum("bpd,bd->bp", probe_keys, eval_w).unsqueeze(-1)
        dist = torch.linalg.vector_norm(eval_w - target_rule, dim=-1)
        return preds, dist, retained

    def step(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        *,
        return_features: bool = False,
        allow_step0_snap: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Execute one strictly prequential predict-then-update step (ZERO label leakage)."""
        B = x.shape[0]
        device, dtype = x.device, x.dtype

        w_old = state["w_active"]
        P_old = state["P_active"]
        am_old = state["active_meta"]
        run_len_old = am_old[:, 0]
        new_ev_old = am_old[:, 1]
        active_sid_old = am_old[:, 2]
        sv_old = state["slot_valid"]
        sm_old = state["slot_meta"]

        # 1. Strict pre-reveal prediction BEFORE observing y_t
        pred = self.predict(state, x)  # (B, 1)
        y_flat = y.squeeze(-1) if y.ndim == 2 else y

        # 2. Exact pre-update leverage h_pre = x^T P x
        if self.cov_mode in ("packed", "dense"):
            P_dense = self._unpack_sym(P_old) if self.cov_mode == "packed" else P_old
            h_pre = (x * torch.einsum("bij,bj->bi", P_dense, x)).sum(dim=-1).clamp(min=0.0)
        elif self.cov_mode == "diag":
            h_pre = (x * (P_old * x)).sum(dim=-1).clamp(min=0.0)
        else:
            h_pre = (P_old.squeeze(-1) * (x * x).sum(dim=-1)).clamp(min=0.0)

        # 3. Prequential Gaussian log-likelihoods for {active, new_regime, dormant_1..K}
        x_norm2 = (x * x).sum(dim=-1)
        v_new = (x_norm2 / float(self.key_dim) + self.sigma2).clamp(min=_LOG_MIN_VAR)
        ll_new = -0.5 * (torch.log(v_new) + (y_flat * y_flat) / v_new)

        is_cold_zero = (run_len_old < 0.5) & (active_sid_old < -0.5)
        if self.cov_mode in ("diag", "scalar"):
            dof_scale = (
                run_len_old.clamp(min=1.0)
                / (run_len_old - float(self.key_dim)).clamp(min=1.0)
            ).clamp(max=4.0)
            h_eff = h_pre * dof_scale
        else:
            h_eff = h_pre
        v_active_raw = torch.full_like(v_new, self.sigma2) * (1.0 + h_eff)
        v_active = torch.where(
            is_cold_zero,
            v_new,
            torch.minimum(v_active_raw, 3.0 * v_new),
        ).clamp(min=_LOG_MIN_VAR)
        sq_err_active = (y_flat - pred.squeeze(-1)).square()
        ll_active = -0.5 * (torch.log(v_active) + sq_err_active / v_active)

        step_new_llr = ll_new - ll_active
        new_ev_cand = (self.evidence_decay * new_ev_old + step_new_llr).clamp(min=0.0)

        # Zero-byte Huber surprise gating on mature active fit
        is_mature_pre = run_len_old >= float(self.min_park_run_len)
        z_active = torch.sqrt((sq_err_active / v_active).clamp(min=0.0) + _EPS)
        huber_w = (2.5 / z_active).clamp(max=1.0).square()
        obs_weight = torch.where(is_mature_pre, huber_w, torch.ones_like(huber_w))
        w_upd, P_upd, _ = self._leverage_and_rls_update(
            w_old, P_old, x, y_flat, forgetting=1.0, obs_weight=obs_weight
        )

        # Evaluate dormant slots
        if self.num_slots > 0:
            slot_w = self._reconstruct_slots(state)  # (B, K, d) FP32 scratch
            slot_valid = sv_old > 0  # (B, K) bool
            slot_lru = sm_old[:, :, 0] + 1.0
            slot_ev_old = sm_old[:, :, 1]

            slot_pred = torch.einsum("bkd,bd->bk", slot_w, x)  # (B, K)
            v_slot = self._slot_predictive_variance(state, x, x_norm2, v_new)
            ll_slot = -0.5 * (
                torch.log(v_slot) + (y_flat.unsqueeze(-1) - slot_pred).square() / v_slot
            )
            ref_ll = torch.where(is_mature_pre, ll_active, ll_new)
            step_slot_llr = ll_slot - ref_ll.unsqueeze(-1)

            K = self.num_slots
            slot_idx_grid = torch.arange(K, device=device).unsqueeze(0)
            same_as_active = slot_idx_grid == active_sid_old.round().to(torch.long).unsqueeze(-1)
            elig_slot = slot_valid & (~same_as_active)

            # During a mature stationary regime, decay evidence via Page-CUSUM
            # (evidence_decay < 1) to prevent false alarms; during an immature
            # post-switch identification window (active_sid < 0), accumulate exact
            # undecayed sequential Bayesian LLR over the new segment!
            in_id_window = (~is_mature_pre) & (active_sid_old < -0.5)
            eff_decay = torch.where(
                in_id_window,
                torch.ones_like(run_len_old),
                torch.full_like(run_len_old, self.evidence_decay),
            ).unsqueeze(-1)
            slot_ev_cand = (eff_decay * slot_ev_old + step_slot_llr).clamp(min=0.0)
            slot_ev_cand = torch.where(elig_slot, slot_ev_cand, torch.zeros_like(slot_ev_cand))

            ev_for_max = torch.where(elig_slot, slot_ev_cand, torch.full_like(slot_ev_cand, -1e9))
            best_slot_ev, best_slot_idx = ev_for_max.max(dim=-1)
            has_elig_slot = elig_slot.any(dim=-1)
            best_slot_ev_clean = torch.where(
                has_elig_slot, best_slot_ev, torch.zeros_like(best_slot_ev)
            )
            # Runner-up eligible slot evidence (prevents 1-step multi-slot collision when K >= 2)
            if K >= 2:
                top2_vals = ev_for_max.topk(2, dim=-1).values
                has_second = elig_slot.to(torch.int64).sum(dim=-1) >= 2
                second_slot_ev_clean = torch.where(
                    has_second, top2_vals[:, 1], torch.zeros_like(best_slot_ev)
                )
            else:
                has_second = torch.zeros((B,), device=device, dtype=torch.bool)
                second_slot_ev_clean = torch.zeros((B,), device=device, dtype=dtype)

            batch_idx = torch.arange(B, device=device)
            best_step_slot_llr = torch.where(
                has_elig_slot,
                step_slot_llr[batch_idx, best_slot_idx],
                torch.zeros_like(step_new_llr),
            )
            step_slot_vs_new = (ll_slot - ll_new.unsqueeze(-1)).clamp(min=0.0)
        else:
            slot_lru = sm_old[:, :, 0]
            slot_ev_cand = sm_old[:, :, 1]
            has_elig_slot = torch.zeros((B,), device=device, dtype=torch.bool)
            has_second = torch.zeros((B,), device=device, dtype=torch.bool)
            best_slot_ev_clean = torch.zeros((B,), device=device, dtype=dtype)
            second_slot_ev_clean = torch.zeros((B,), device=device, dtype=dtype)
            best_slot_idx = torch.zeros((B,), device=device, dtype=torch.long)
            best_step_slot_llr = torch.zeros((B,), device=device, dtype=dtype)
            step_slot_vs_new = torch.zeros_like(sm_old[:, :, 1])

        # 4. Build 8 causal router features
        router_feat: Optional[torch.Tensor] = None
        is_neural_router = (self.router is not None) and (
            not isinstance(self.router, ValidationTunedLLRGate)
        )
        if is_neural_router or return_features:
            z2_active = (sq_err_active / v_active).clamp(max=25.0)
            router_feat = torch.stack(
                [
                    best_slot_ev_clean.clamp(-10.0, 30.0) * 0.1,
                    new_ev_cand.clamp(-10.0, 30.0) * 0.1,
                    (best_slot_ev_clean - new_ev_cand).clamp(-20.0, 20.0) * 0.2,
                    best_step_slot_llr.clamp(-20.0, 20.0) * 0.2,
                    step_new_llr.clamp(-20.0, 20.0) * 0.2,
                    z2_active * 0.1,
                    (run_len_old / 20.0).clamp(max=2.0),
                    has_elig_slot.to(dtype),
                ],
                dim=-1,
            )

        # 5. Routing decision: {stay_active, reactivate_best_slot, spawn_new}
        if is_neural_router:
            assert router_feat is not None
            probs = self.router.predict_probs(
                router_feat, has_valid_slot=has_elig_slot, temperature=self.router_temp
            )
            action = probs.argmax(dim=-1)
            do_reactivate = (action == 1) & has_elig_slot
            do_spawn = action == 2
        else:
            sw_thr = (
                self.router.switch_threshold
                if isinstance(self.router, ValidationTunedLLRGate)
                else self.switch_threshold
            )
            rm_thr = (
                self.router.reactivate_margin
                if isinstance(self.router, ValidationTunedLLRGate)
                else self.reactivate_margin
            )
            is_mature = run_len_old >= float(self.min_park_run_len)
            active_failed = is_mature & (
                (new_ev_cand >= sw_thr)
                | (has_elig_slot & (best_slot_ev_clean >= sw_thr))
            )
            second_plausible = has_second & (second_slot_ev_clean > new_ev_cand)
            beats_runner_up = (~second_plausible) | (
                best_slot_ev_clean >= second_slot_ev_clean + 0.5 * rm_thr
            )
            direct_react = (
                active_failed
                & has_elig_slot
                & beats_runner_up
                & (best_slot_ev_clean >= new_ev_cand + 0.25 * rm_thr)
            )
            direct_spawn = active_failed & (~direct_react)

            min_snap_rl = 0.0 if allow_step0_snap else 1.0
            immature_snap = (
                (~is_mature)
                & (run_len_old >= min_snap_rl)
                & (active_sid_old < -0.5)
                & has_elig_slot
                & beats_runner_up
                & (best_slot_ev_clean >= rm_thr)
            )
            do_reactivate = direct_react | immature_snap
            do_spawn = direct_spawn

        if valid is not None:
            do_reactivate = do_reactivate & valid
            do_spawn = do_spawn & valid
        do_switch = do_reactivate | do_spawn

        # 6. Prepare next dormant bank state (age + evidence + park)
        sm_updated = torch.stack([slot_lru, slot_ev_cand, sm_old[:, :, 2]], dim=-1)
        state_mid = dict(state)
        state_mid["slot_meta"] = sm_updated.contiguous()

        # Read target slot vector & reactivation P BEFORE parking (critical when K == 1)
        if self.num_slots > 0:
            slot_w_mid = self._reconstruct_slots(state_mid)
            batch_idx = torch.arange(B, device=device)
            w_target_slot = slot_w_mid[batch_idx, best_slot_idx].clone()
            P_react_init = self._init_P_reactivate(state_mid, best_slot_idx, device, dtype)
        else:
            w_target_slot = torch.zeros_like(w_old)
            P_react_init = self._init_P(B, self._reactivation_precision(), device, dtype)

        do_park = do_switch & (run_len_old >= float(self.min_park_run_len))
        protected = torch.where(
            do_reactivate, best_slot_idx, torch.full_like(best_slot_idx, -1)
        )
        state_parked, park_slot_idx, park_wrote = self._park_into_slots(
            state_mid,
            w_old,
            run_len_old,
            do_park=do_park,
            protected_slot=protected,
        )

        # Optional mutable-slot writeback ablation (only when readonly_dormant=False)
        if (not self.readonly_dormant) and self.num_slots > 0:
            writeback_mask = (~do_switch) & (active_sid_old >= -0.5)
            if valid is not None:
                writeback_mask = writeback_mask & valid
            if bool(writeback_mask.any().item()):
                state_parked = self._writeback_active_slot(
                    state_parked,
                    w_upd,
                    active_sid_old.round().to(torch.long),
                    writeback_mask,
                )

        # 7. Candidate active states for {stay, reactivate, spawn}
        w_react_upd, P_react_upd, _ = self._leverage_and_rls_update(
            w_target_slot, P_react_init, x, y_flat, forgetting=1.0
        )

        w_spawn_init = torch.zeros_like(w_old)
        P_spawn_init = self._init_P_cold(B, device=device, dtype=dtype)
        w_spawn_upd, P_spawn_upd, _ = self._leverage_and_rls_update(
            w_spawn_init, P_spawn_init, x, y_flat, forgetting=1.0
        )

        r_w = do_reactivate.unsqueeze(-1)
        s_w = do_spawn.unsqueeze(-1)
        r_p = do_reactivate.view(B, *([1] * (P_upd.ndim - 1)))
        s_p = do_spawn.view(B, *([1] * (P_upd.ndim - 1)))

        w_next = torch.where(r_w, w_react_upd, torch.where(s_w, w_spawn_upd, w_upd))
        P_next = torch.where(r_p, P_react_upd, torch.where(s_p, P_spawn_upd, P_upd))

        run_len_next = torch.where(do_switch, torch.ones_like(run_len_old), run_len_old + 1.0)
        new_ev_next = torch.where(do_switch, torch.zeros_like(new_ev_cand), new_ev_cand)
        active_sid_next = torch.where(
            do_reactivate,
            best_slot_idx.to(dtype),
            torch.where(do_spawn, torch.full_like(active_sid_old, -1.0), active_sid_old),
        )
        am_next = torch.stack([run_len_next, new_ev_next, active_sid_next], dim=-1)

        sm_next = state_parked["slot_meta"].clone()
        if self.num_slots > 0:
            # On reactivation, zero all slot evidences. On cold spawn, seed eligible
            # pre-existing dormant slots with step_slot_vs_new (excluding any newly
            # parked outgoing slot) so step-0 identification evidence is preserved.
            park_oh = (
                F.one_hot(park_slot_idx.clamp(min=0, max=self.num_slots - 1), num_classes=self.num_slots).to(torch.bool)
                & do_park.unsqueeze(-1)
            )
            spawn_seed_ev = torch.where(
                elig_slot & (~park_oh), step_slot_vs_new, torch.zeros_like(step_slot_vs_new)
            )
            sm_next[:, :, 1] = torch.where(
                do_reactivate.unsqueeze(-1),
                torch.zeros_like(sm_next[:, :, 1]),
                torch.where(do_spawn.unsqueeze(-1), spawn_seed_ev, sm_next[:, :, 1]),
            )
            oh_react = (
                F.one_hot(best_slot_idx, num_classes=self.num_slots).to(torch.bool)
                & do_reactivate.unsqueeze(-1)
            )
            sm_next[:, :, 0] = torch.where(
                oh_react, torch.zeros_like(sm_next[:, :, 0]), sm_next[:, :, 0]
            )

        out_state = dict(state_parked)
        out_state["w_active"] = w_next
        out_state["P_active"] = P_next
        out_state["active_meta"] = am_next
        out_state["slot_meta"] = sm_next

        out_state = self._after_step_hook(
            out_state,
            x,
            valid,
            do_switch,
            do_reactivate,
            run_len_next,
            active_sid_next,
        )

        # 8. Freeze padded steps (valid == False)
        if valid is not None:
            v_w = valid.unsqueeze(-1)
            pred = torch.where(v_w, pred, torch.zeros_like(pred))
            for k in out_state:
                t_new = out_state[k]
                t_old = state[k]
                v_k = valid.view(B, *([1] * (t_new.ndim - 1)))
                out_state[k] = torch.where(v_k, t_new, t_old).contiguous()
        else:
            out_state = {k: v.contiguous() for k, v in out_state.items()}

        info: Dict[str, torch.Tensor] = {
            "switch": do_switch,
            "reactivate": do_reactivate,
            "spawn": do_spawn,
            "park": do_park,
            "park_slot_idx": park_slot_idx,
            "park_wrote": park_wrote,
            "active_slot_id": active_sid_old.round().to(torch.int64),
            "best_slot_idx": best_slot_idx,
        }
        if router_feat is not None:
            info["router_features"] = router_feat
        return pred, out_state, info

    def _supplied_id_transition(
        self,
        state: Dict[str, torch.Tensor],
        tracker: _EvaluatorLineageTracker,
        new_rid: torch.Tensor,
        prev_rid: torch.Tensor,
        do_trans: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply exact supplied-regime-ID switch BEFORE predicting step ``t``."""
        B = new_rid.shape[0]
        device = new_rid.device
        dtype = state["w_active"].dtype

        zero_b = torch.zeros((B,), device=device, dtype=torch.bool)
        if not bool(do_trans.any().item()):
            return state, zero_b, zero_b, zero_b

        state = self._clone_state(state)
        # 1. Check whether new_rid currently survives in dormant bank BEFORE parking
        if self.num_slots > 0:
            slot_valid = state["slot_valid"] > 0
            match = slot_valid & (tracker.slot_lineage == new_rid.unsqueeze(-1))
            has_match = match.any(dim=-1) & do_trans
            lru = state["slot_meta"][:, :, 0]
            scores = torch.where(match, -lru, torch.full_like(lru, -1e9))
            best_idx = scores.argmax(dim=-1)
            slot_w_pre = self._reconstruct_slots(state)
            batch_idx = torch.arange(B, device=device)
            w_target = slot_w_pre[batch_idx, best_idx].clone()
            P_react = self._init_P_reactivate(state, best_idx, device, dtype)
        else:
            has_match = zero_b
            best_idx = torch.zeros((B,), device=device, dtype=torch.long)
            w_target = torch.zeros_like(state["w_active"])
            P_react = self._init_P_cold(B, device=device, dtype=dtype)

        # 2. Park current mature active fit (outgoing regime = prev_rid)
        run_len = state["active_meta"][:, 0]
        do_park = do_trans & (run_len >= float(self.min_park_run_len))
        protected = torch.where(has_match, best_idx, torch.full_like(best_idx, -1))
        state, park_idx, park_wrote = self._park_into_slots(
            state,
            state["w_active"],
            run_len,
            do_park=do_park,
            protected_slot=protected,
        )
        tracker.record_park(park_wrote, park_idx, prev_rid)

        # 3. Switch active state to reactivated slot (if retained) or fresh cold spawn
        do_spawn = do_trans & (~has_match)
        P_cold = self._init_P_cold(B, device=device, dtype=dtype)
        w_cold = torch.zeros_like(state["w_active"])

        r_w = has_match.unsqueeze(-1)
        s_w = do_spawn.unsqueeze(-1)
        r_p = has_match.view(B, *([1] * (P_react.ndim - 1)))
        s_p = do_spawn.view(B, *([1] * (P_cold.ndim - 1)))

        state["w_active"] = torch.where(
            r_w, w_target, torch.where(s_w, w_cold, state["w_active"])
        ).contiguous()
        state["P_active"] = torch.where(
            r_p, P_react, torch.where(s_p, P_cold, state["P_active"])
        ).contiguous()

        am = state["active_meta"].clone()
        am[:, 0] = torch.where(do_trans, torch.zeros_like(am[:, 0]), am[:, 0])
        am[:, 1] = torch.where(do_trans, torch.zeros_like(am[:, 1]), am[:, 1])
        am[:, 2] = torch.where(
            has_match,
            best_idx.to(dtype),
            torch.where(do_spawn, torch.full_like(am[:, 2], -1.0), am[:, 2]),
        )
        state["active_meta"] = am.contiguous()

        if self.num_slots > 0:
            sm = state["slot_meta"].clone()
            sm[:, :, 1] = torch.where(
                do_trans.unsqueeze(-1), torch.zeros_like(sm[:, :, 1]), sm[:, :, 1]
            )
            oh_react = (
                F.one_hot(best_idx, num_classes=self.num_slots).to(torch.bool)
                & has_match.unsqueeze(-1)
            )
            sm[:, :, 0] = torch.where(
                oh_react, torch.zeros_like(sm[:, :, 0]), sm[:, :, 0]
            )
            state["slot_meta"] = sm.contiguous()

        return state, has_match, do_spawn, do_park

    def _step_rls_only(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact predict-then-RLS-update step used in supplied-regime-ID mode."""
        B = x.shape[0]
        pred = self.predict(state, x)
        y_flat = y.squeeze(-1) if y.ndim == 2 else y
        w_upd, P_upd, _ = self._leverage_and_rls_update(
            state["w_active"], state["P_active"], x, y_flat, forgetting=1.0, obs_weight=None
        )
        am = state["active_meta"].clone()
        run_len_next = am[:, 0] + 1.0
        am[:, 0] = run_len_next
        active_sid_next = am[:, 2]

        out_state = dict(state)
        out_state["w_active"] = w_upd
        out_state["P_active"] = P_upd
        out_state["active_meta"] = am

        if self.num_slots > 0:
            sm = state["slot_meta"].clone()
            sm[:, :, 0] = sm[:, :, 0] + 1.0
            out_state["slot_meta"] = sm

        false_b = torch.zeros((B,), device=x.device, dtype=torch.bool)
        out_state = self._after_step_hook(
            out_state,
            x,
            valid,
            false_b,
            false_b,
            run_len_next,
            active_sid_next,
        )

        if valid is not None:
            v_w = valid.unsqueeze(-1)
            pred = torch.where(v_w, pred, torch.zeros_like(pred))
            for k in out_state:
                t_new = out_state[k]
                t_old = state[k]
                v_k = valid.view(B, *([1] * (t_new.ndim - 1)))
                out_state[k] = torch.where(v_k, t_new, t_old).contiguous()
        else:
            out_state = {k: v.contiguous() for k, v in out_state.items()}
        return pred, out_state

    @torch.no_grad()
    def run_stream(
        self,
        stream: Any,
        *,
        supplied_regime_ids: bool = False,
        return_router_features: bool = False,
        return_w_history: bool = False,
        init_est_lambdas: Optional[torch.Tensor] = None,
    ) -> RelearningStreamResult:
        """Run a full stream strictly prequentially with exact byte verification.

        When ``supplied_regime_ids=False`` (default), the policy is 100% causal
        and NEVER reads ``stream.regime_ids`` (which is used strictly by the
        evaluator-only ``_EvaluatorLineageTracker``).
        """
        keys: torch.Tensor = stream.keys
        values: torch.Tensor = stream.values
        valid_mask: torch.Tensor = stream.valid_mask
        B, T, _ = keys.shape
        device, dtype = keys.device, keys.dtype

        state = self.init_state(B, device=device, dtype=dtype)
        if init_est_lambdas is not None and "est_lambdas" in state:
            el = init_est_lambdas.to(device=device, dtype=dtype)
            if el.ndim == 1:
                el = el.unsqueeze(0).expand(B, -1)
            state["est_lambdas"] = el.contiguous().clone()

        regime_ids = infer_stream_regime_ids(stream)
        if supplied_regime_ids and regime_ids is None:
            raise ValueError("supplied_regime_ids=True requires stream.regime_ids.")

        tracker: Optional[_EvaluatorLineageTracker] = None
        if regime_ids is not None:
            max_rid = int(regime_ids.max().item()) if regime_ids.numel() > 0 else 0
            tracker = _EvaluatorLineageTracker(B, self.num_slots, max_rid, device)

        preds = torch.empty((B, T, 1), device=device, dtype=dtype)
        switches = torch.zeros((B, T), device=device, dtype=torch.bool)
        reactivates = torch.zeros((B, T), device=device, dtype=torch.bool)
        spawns = torch.zeros((B, T), device=device, dtype=torch.bool)
        parks = torch.zeros((B, T), device=device, dtype=torch.bool)
        active_sids = torch.full((B, T), -1, device=device, dtype=torch.int64)
        w_hist = (
            torch.empty((B, T, self.key_dim), device=device, dtype=dtype)
            if return_w_history
            else None
        )
        feat_buf = (
            torch.zeros((B, T, ROUTER_NUM_FEATURES), device=device, dtype=dtype)
            if return_router_features
            else None
        )

        prev_rid = torch.full((B,), -1, device=device, dtype=torch.int64)

        for t in range(T):
            v_t = valid_mask[:, t]
            if supplied_regime_ids:
                assert regime_ids is not None and tracker is not None
                rid_t = regime_ids[:, t]
                do_trans = v_t & (prev_rid >= 0) & (rid_t != prev_rid) & (rid_t >= 0)
                state, react_t, spawn_t, park_t = self._supplied_id_transition(
                    state, tracker, rid_t, prev_rid, do_trans
                )
                if w_hist is not None:
                    w_hist[:, t] = state["w_active"]
                active_sids[:, t] = state["active_meta"][:, 2].round().to(torch.int64)
                pred_t, state = self._step_rls_only(
                    state, keys[:, t], values[:, t], valid=v_t
                )
                preds[:, t] = pred_t
                switches[:, t] = do_trans
                reactivates[:, t] = react_t
                spawns[:, t] = spawn_t
                parks[:, t] = park_t
                tracker.observe_step(rid_t, v_t, do_trans)
                prev_rid = torch.where(v_t & (rid_t >= 0), rid_t, prev_rid)
            else:
                if w_hist is not None:
                    w_hist[:, t] = state["w_active"]
                pred_t, state, info = self.step(
                    state,
                    keys[:, t],
                    values[:, t],
                    valid=v_t,
                    return_features=return_router_features,
                )
                preds[:, t] = pred_t
                switches[:, t] = info["switch"]
                reactivates[:, t] = info["reactivate"]
                spawns[:, t] = info["spawn"]
                parks[:, t] = info["park"]
                active_sids[:, t] = info["active_slot_id"]
                if feat_buf is not None:
                    feat_buf[:, t] = info["router_features"]

                if tracker is not None and regime_ids is not None:
                    rid_t = regime_ids[:, t]
                    parked_rid = tracker.active_majority_regime(rid_t)
                    tracker.record_park(info["park_wrote"], info["park_slot_idx"], parked_rid)
                    tracker.observe_step(rid_t, v_t, info["switch"])

        measured_bytes = state_storage_bytes(state, B)
        if measured_bytes != self.persistent_bytes:
            raise AssertionError(
                f"Byte mismatch in {self.__class__.__name__}: "
                f"measured {measured_bytes} != {self.persistent_bytes}"
            )
        return RelearningStreamResult(
            predictions=preds,
            final_state=state,
            persistent_bytes=measured_bytes,
            switch_events=switches,
            reactivate_events=reactivates,
            spawn_events=spawns,
            park_events=parks,
            active_slot_ids=active_sids,
            slot_lineage=(None if tracker is None else tracker.slot_lineage),
            w_active_history=w_hist,
            router_features=feat_buf,
        )


# ---------------------------------------------------------------------------
# 1A. PackedIndependentBank (413 B at K=5, d=8!)
# ---------------------------------------------------------------------------


class PackedIndependentBank(_BasePackedDormantBank):
    """Active packed RLS + ``K`` independent FP32 slots with ``uint8`` valid flags.

    Exact per-history physical bytes (``cov_mode="packed"``):
    - Active RLS: ``4*(d + d*(d+1)//2 + 3)`` = ``188 B`` at ``d=8``
    - Per dormant slot: ``4*d`` (``slot_w``) + ``1`` (``slot_valid uint8``) +
      ``12`` (``slot_meta fp32 [lru, ev, obs]``) = ``45 B/slot`` at ``d=8``
    - At ``d=8, K=5``: ``188 + 5 * 45 = 413 B`` EXACTLY!
    """

    @property
    def slot_bytes(self) -> int:
        return self.key_dim * 4 + 1 + 12

    @property
    def persistent_bytes(self) -> int:
        return self.active_bytes + self.num_slots * self.slot_bytes

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        state = self._init_active_state(batch_size, device=device, dtype=dtype)
        state["slot_w"] = torch.zeros(
            (batch_size, self.num_slots, self.key_dim), device=device, dtype=dtype
        )
        return state

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        return state["slot_w"]

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        B = w_to_park.shape[0]
        device, dtype = w_to_park.device, w_to_park.dtype
        zero_idx = torch.zeros((B,), device=device, dtype=torch.int64)
        zero_bool = torch.zeros((B,), device=device, dtype=torch.bool)
        if self.num_slots == 0 or not bool(do_park.any().item()):
            return state, zero_idx, zero_bool

        slot_w = state["slot_w"]
        slot_valid = state["slot_valid"]
        slot_meta = state["slot_meta"]
        K = self.num_slots

        target_idx, is_dup = self._select_park_slot(
            slot_w, slot_valid > 0, slot_meta[:, :, 0], w_to_park, protected_slot
        )
        write_flag = do_park & ((~is_dup) | (not self.readonly_dormant))

        oh = F.one_hot(target_idx, num_classes=K).to(dtype)
        write_w_mask = (oh * write_flag.to(dtype).unsqueeze(-1)).unsqueeze(-1)
        slot_w_new = slot_w * (1.0 - write_w_mask) + w_to_park.unsqueeze(1) * write_w_mask

        valid_new, meta_new = self._update_slot_flags_and_meta(
            slot_valid, slot_meta, target_idx, obs_count, do_park, is_dup, write_flag
        )
        out = dict(state)
        out["slot_w"] = slot_w_new.contiguous()
        out["slot_valid"] = valid_new
        out["slot_meta"] = meta_new
        return out, target_idx, write_flag

    def _writeback_active_slot(
        self,
        state: Dict[str, torch.Tensor],
        w_upd: torch.Tensor,
        slot_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        K = self.num_slots
        oh = F.one_hot(slot_idx.clamp(min=0, max=K - 1), num_classes=K).to(w_upd.dtype)
        m = (oh * mask.to(w_upd.dtype).unsqueeze(-1)).unsqueeze(-1)
        out = dict(state)
        out["slot_w"] = (state["slot_w"] * (1.0 - m) + w_upd.unsqueeze(1) * m).contiguous()
        return out

    def _erase_slot_mask(
        self,
        state: Dict[str, torch.Tensor],
        erase_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.num_slots == 0 or not bool(erase_mask.any().item()):
            return state
        out = self._clone_state(state)
        keep_f = (~erase_mask).to(out["slot_w"].dtype)
        keep_u8 = (~erase_mask).to(torch.uint8)
        out["slot_w"] = (out["slot_w"] * keep_f.unsqueeze(-1)).contiguous()
        out["slot_valid"] = (out["slot_valid"] * keep_u8).contiguous()
        out["slot_meta"] = (out["slot_meta"] * keep_f.unsqueeze(-1)).contiguous()
        return out


# ---------------------------------------------------------------------------
# 1B. FP16IndependentBank (333 B at K=5, 420 B at K=8!)
# ---------------------------------------------------------------------------


class FP16IndependentBank(_BasePackedDormantBank):
    """Active FP32 packed RLS + ``K`` physical ``torch.float16`` dormant slots.

    Exact per-history physical bytes (``cov_mode="packed"``):
    - Active RLS: ``188 B`` at ``d=8``
    - Per dormant slot: ``2*d`` (``slot_w_fp16`` in ``torch.float16``) + ``1``
      (``slot_valid uint8``) + ``12`` (``slot_meta fp32``) = ``29 B/slot`` at ``d=8``
    - At ``d=8, K=5``: ``188 + 5 * 29 = 333 B``!
    - At ``d=8, K=8``: ``188 + 8 * 29 = 420 B`` (8 full-rank slots under 425 B)!

    Upcasts ``slot_w_fp16`` to FP32 strictly inside temporary scratch on readout.
    """

    @property
    def slot_bytes(self) -> int:
        return self.key_dim * 2 + 1 + 12

    @property
    def persistent_bytes(self) -> int:
        return self.active_bytes + self.num_slots * self.slot_bytes

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        state = self._init_active_state(batch_size, device=device, dtype=dtype)
        state["slot_w_fp16"] = torch.zeros(
            (batch_size, self.num_slots, self.key_dim), device=device, dtype=torch.float16
        )
        return state

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Upcast strictly in temporary scratch; persistent tensor remains physical float16
        return state["slot_w_fp16"].to(dtype=state["w_active"].dtype)

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        B = w_to_park.shape[0]
        device = w_to_park.device
        zero_idx = torch.zeros((B,), device=device, dtype=torch.int64)
        zero_bool = torch.zeros((B,), device=device, dtype=torch.bool)
        if self.num_slots == 0 or not bool(do_park.any().item()):
            return state, zero_idx, zero_bool

        slot_w_f32 = self._reconstruct_slots(state)
        slot_valid = state["slot_valid"]
        slot_meta = state["slot_meta"]
        K = self.num_slots

        target_idx, is_dup = self._select_park_slot(
            slot_w_f32, slot_valid > 0, slot_meta[:, :, 0], w_to_park, protected_slot
        )
        write_flag = do_park & ((~is_dup) | (not self.readonly_dormant))

        oh = F.one_hot(target_idx, num_classes=K).to(torch.bool)
        write_mask = (oh & write_flag.unsqueeze(-1)).unsqueeze(-1)
        w_park_fp16 = w_to_park.to(torch.float16).unsqueeze(1).expand(-1, K, -1)
        slot_w_fp16_new = torch.where(write_mask, w_park_fp16, state["slot_w_fp16"])

        valid_new, meta_new = self._update_slot_flags_and_meta(
            slot_valid, slot_meta, target_idx, obs_count, do_park, is_dup, write_flag
        )
        out = dict(state)
        out["slot_w_fp16"] = slot_w_fp16_new.contiguous()
        out["slot_valid"] = valid_new
        out["slot_meta"] = meta_new
        return out, target_idx, write_flag

    def _writeback_active_slot(
        self,
        state: Dict[str, torch.Tensor],
        w_upd: torch.Tensor,
        slot_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        K = self.num_slots
        oh = F.one_hot(slot_idx.clamp(min=0, max=K - 1), num_classes=K).to(torch.bool)
        write_mask = (oh & mask.unsqueeze(-1)).unsqueeze(-1)
        w_fp16 = w_upd.to(torch.float16).unsqueeze(1).expand(-1, K, -1)
        out = dict(state)
        out["slot_w_fp16"] = torch.where(write_mask, w_fp16, state["slot_w_fp16"]).contiguous()
        return out

    def _erase_slot_mask(
        self,
        state: Dict[str, torch.Tensor],
        erase_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.num_slots == 0 or not bool(erase_mask.any().item()):
            return state
        out = self._clone_state(state)
        keep_f32 = (~erase_mask).to(out["slot_meta"].dtype)
        keep_u8 = (~erase_mask).to(torch.uint8)
        out["slot_w_fp16"] = torch.where(
            erase_mask.unsqueeze(-1), torch.zeros_like(out["slot_w_fp16"]), out["slot_w_fp16"]
        ).contiguous()
        out["slot_valid"] = (out["slot_valid"] * keep_u8).contiguous()
        out["slot_meta"] = (out["slot_meta"] * keep_f32.unsqueeze(-1)).contiguous()
        return out


# ---------------------------------------------------------------------------
# 1C. RankOnlySubspaceBank (Shared Basis + Compact r-dim Coords, Discards Residuals)
# ---------------------------------------------------------------------------


class RankOnlySubspaceBank(_BasePackedDormantBank):
    """Active RLS + shared orthonormal basis ``U`` (online PCA) + ``r``-dim coords.

    Discards all out-of-subspace residuals. Supports both FP32 and FP16 coordinates
    and ``uint8`` slot validity flags.
    """

    def __init__(
        self,
        key_dim: int = 8,
        subspace_rank: int = 4,
        num_slots: int = 6,
        *,
        coord_dtype: torch.dtype | str = torch.float32,
        online_basis: bool = True,
        **kwargs: Any,
    ) -> None:
        if not (1 <= int(subspace_rank) <= int(key_dim)):
            raise ValueError(
                f"subspace_rank must be in [1, key_dim={key_dim}], got {subspace_rank}"
            )
        self.subspace_rank = int(subspace_rank)
        self.coord_dtype = _resolve_coord_dtype(coord_dtype)
        self.coord_elem_bytes = 2 if self.coord_dtype == torch.float16 else 4
        self.online_basis = bool(online_basis)
        super().__init__(key_dim=key_dim, num_slots=num_slots, **kwargs)

    @property
    def basis_bytes(self) -> int:
        return (self.key_dim * self.subspace_rank * 4) if self.online_basis else 0

    @property
    def slot_bytes(self) -> int:
        return self.subspace_rank * self.coord_elem_bytes + 1 + 12

    @property
    def persistent_bytes(self) -> int:
        return self.active_bytes + self.basis_bytes + self.num_slots * self.slot_bytes

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        state = self._init_active_state(batch_size, device=device, dtype=dtype)
        if self.online_basis:
            state["basis_U"] = torch.zeros(
                (batch_size, self.key_dim, self.subspace_rank), device=device, dtype=dtype
            )
        state["slot_coords"] = torch.zeros(
            (batch_size, self.num_slots, self.subspace_rank),
            device=device,
            dtype=self.coord_dtype,
        )
        return state

    def _slot_stored_mask(
        self, state: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if self.online_basis:
            return None
        B = state["w_active"].shape[0]
        mask = torch.zeros(
            (B, self.num_slots, self.key_dim), device=state["w_active"].device, dtype=torch.bool
        )
        mask[:, :, : self.subspace_rank] = True
        return mask

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        coords_f32 = state["slot_coords"].to(dtype=state["w_active"].dtype)
        if self.online_basis:
            return torch.einsum("bdr,bkr->bkd", state["basis_U"], coords_f32)
        B, K, r = coords_f32.shape
        out = torch.zeros(
            (B, K, self.key_dim), device=coords_f32.device, dtype=coords_f32.dtype
        )
        out[:, :, :r] = coords_f32
        return out

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        B = w_to_park.shape[0]
        device, dtype = w_to_park.device, w_to_park.dtype
        zero_idx = torch.zeros((B,), device=device, dtype=torch.int64)
        zero_bool = torch.zeros((B,), device=device, dtype=torch.bool)
        if self.num_slots == 0 or not bool(do_park.any().item()):
            return state, zero_idx, zero_bool

        slot_w_recon = self._reconstruct_slots(state)
        slot_valid = state["slot_valid"]
        slot_meta = state["slot_meta"]
        K = self.num_slots
        r = self.subspace_rank

        target_idx, is_dup = self._select_park_slot(
            slot_w_recon, slot_valid > 0, slot_meta[:, :, 0], w_to_park, protected_slot
        )
        write_flag = do_park & ((~is_dup) | (not self.readonly_dormant))
        oh_bool = F.one_hot(target_idx, num_classes=K).to(torch.bool)

        coords_f32 = state["slot_coords"].to(dtype=dtype).clone()
        out = dict(state)

        if self.online_basis:
            basis_U_new = state["basis_U"].clone()
            if bool(write_flag.any().item()):
                col_norms = torch.linalg.vector_norm(basis_U_new, dim=1)  # (B, r)
                col_empty = col_norms < 1e-4
                has_empty_col = col_empty.any(dim=-1)
                first_empty_col = col_empty.to(torch.int64).argmax(dim=-1)

                proj = torch.einsum("bdr,bd->br", basis_U_new, w_to_park)
                w_perp = w_to_park - torch.einsum("bdr,br->bd", basis_U_new, proj)
                perp_norm = torch.linalg.vector_norm(w_perp, dim=-1, keepdim=True)
                do_gs = write_flag & has_empty_col & (perp_norm.squeeze(-1) > 1e-4)

                if bool(do_gs.any().item()):
                    u_unit = w_perp / perp_norm.clamp(min=_EPS)
                    col_oh = F.one_hot(first_empty_col, num_classes=r).to(dtype)
                    gs_mask = (col_oh * do_gs.to(dtype).unsqueeze(-1)).unsqueeze(1)
                    basis_U_new = basis_U_new * (1.0 - gs_mask) + u_unit.unsqueeze(-1) * gs_mask

                do_pca = write_flag & (~has_empty_col)
                if bool(do_pca.any().item()):
                    idx_pca = torch.nonzero(do_pca, as_tuple=False).squeeze(-1)
                    w_old_sub = slot_w_recon[idx_pca]  # (Bp, K, d)
                    v_sub = (slot_valid[idx_pca] > 0).to(dtype).unsqueeze(-1)
                    t_sub = target_idx[idx_pca]
                    oh_sub = F.one_hot(t_sub, num_classes=K).to(dtype).unsqueeze(-1)
                    w_new_sub = w_to_park[idx_pca]

                    w_bank = w_old_sub * (1.0 - oh_sub) * v_sub + w_new_sub.unsqueeze(1) * oh_sub
                    eye_d = torch.eye(self.key_dim, device=device, dtype=dtype).unsqueeze(0)
                    scatter = torch.einsum("bkd,bke->bde", w_bank, w_bank) + 1e-6 * eye_d
                    _, evecs = torch.linalg.eigh(scatter)
                    U_pca = evecs[:, :, -r:].contiguous()
                    basis_U_new[idx_pca] = U_pca
                    coords_reproj = torch.einsum("bdr,bkd->bkr", U_pca, w_old_sub)
                    coords_f32[idx_pca] = coords_reproj * v_sub

                c_park = torch.einsum("bdr,bd->br", basis_U_new, w_to_park)
                write_mask = (oh_bool & write_flag.unsqueeze(-1)).unsqueeze(-1)
                coords_f32 = torch.where(
                    write_mask, c_park.unsqueeze(1).expand(-1, K, -1), coords_f32
                )
            out["basis_U"] = basis_U_new.contiguous()
        else:
            if bool(write_flag.any().item()):
                c_park = w_to_park[:, :r]
                write_mask = (oh_bool & write_flag.unsqueeze(-1)).unsqueeze(-1)
                coords_f32 = torch.where(
                    write_mask, c_park.unsqueeze(1).expand(-1, K, -1), coords_f32
                )

        valid_new, meta_new = self._update_slot_flags_and_meta(
            slot_valid, slot_meta, target_idx, obs_count, do_park, is_dup, write_flag
        )
        out["slot_coords"] = coords_f32.to(dtype=self.coord_dtype).contiguous()
        out["slot_valid"] = valid_new
        out["slot_meta"] = meta_new
        return out, target_idx, write_flag

    def _writeback_active_slot(
        self,
        state: Dict[str, torch.Tensor],
        w_upd: torch.Tensor,
        slot_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        K = self.num_slots
        if self.online_basis:
            c_upd = torch.einsum("bdr,bd->br", state["basis_U"], w_upd)
        else:
            c_upd = w_upd[:, : self.subspace_rank]
        oh = F.one_hot(slot_idx.clamp(min=0, max=K - 1), num_classes=K).to(torch.bool)
        write_mask = (oh & mask.unsqueeze(-1)).unsqueeze(-1)
        out = dict(state)
        c_cast = c_upd.to(dtype=self.coord_dtype).unsqueeze(1).expand(-1, K, -1)
        out["slot_coords"] = torch.where(write_mask, c_cast, state["slot_coords"]).contiguous()
        return out

    def _erase_slot_mask(
        self,
        state: Dict[str, torch.Tensor],
        erase_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.num_slots == 0 or not bool(erase_mask.any().item()):
            return state
        out = self._clone_state(state)
        keep_f = (~erase_mask).to(out["slot_meta"].dtype)
        keep_u8 = (~erase_mask).to(torch.uint8)
        out["slot_coords"] = torch.where(
            erase_mask.unsqueeze(-1), torch.zeros_like(out["slot_coords"]), out["slot_coords"]
        ).contiguous()
        out["slot_valid"] = (out["slot_valid"] * keep_u8).contiguous()
        out["slot_meta"] = (out["slot_meta"] * keep_f.unsqueeze(-1)).contiguous()
        return out


# ---------------------------------------------------------------------------
# 1D. HybridFullResidualBank (Shared Basis + K Shared Slots + F Full Residual Slots)
# ---------------------------------------------------------------------------


class HybridFullResidualBank(_BasePackedDormantBank):
    """Review 1's hybrid: shared coords for all ``K`` slots + ``F`` full residual slots.

    Reserves ``num_full_slots`` full-vector residual slots for the rules with the
    largest out-of-subspace projection residual norm ``||w - U U^T w||_2``.

    Exact per-history physical bytes (``cov_mode="packed"``):
    - Active RLS: ``4*(d + cov_floats + 3)``
    - Shared basis ``basis_U``: ``4*d*r`` B
    - ``K`` shared slots: ``K * (elem*r + 13)`` B
    - ``F`` full residual slots: ``F * (elem*d + 1)`` B (``full_res`` + ``uint8 full_owner``)
    """

    def __init__(
        self,
        key_dim: int = 8,
        subspace_rank: int = 4,
        num_shared_slots: int = 6,
        num_full_slots: int = 2,
        *,
        coord_dtype: torch.dtype | str = torch.float32,
        **kwargs: Any,
    ) -> None:
        if not (1 <= int(subspace_rank) <= int(key_dim)):
            raise ValueError(
                f"subspace_rank must be in [1, key_dim={key_dim}], got {subspace_rank}"
            )
        if num_shared_slots < 0 or num_full_slots < 0:
            raise ValueError("num_shared_slots and num_full_slots must be >= 0")
        if num_shared_slots >= _EMPTY_OWNER:
            raise ValueError(f"num_shared_slots must be < {_EMPTY_OWNER}")
        self.subspace_rank = int(subspace_rank)
        self.num_shared_slots = int(num_shared_slots)
        self.num_full_slots = int(num_full_slots)
        self.coord_dtype = _resolve_coord_dtype(coord_dtype)
        self.coord_elem_bytes = 2 if self.coord_dtype == torch.float16 else 4
        super().__init__(key_dim=key_dim, num_slots=self.num_shared_slots, **kwargs)

    @property
    def basis_bytes(self) -> int:
        return self.key_dim * self.subspace_rank * 4

    @property
    def persistent_bytes(self) -> int:
        shared_part = self.num_shared_slots * (self.subspace_rank * self.coord_elem_bytes + 13)
        full_part = self.num_full_slots * (self.key_dim * self.coord_elem_bytes + 1)
        return self.active_bytes + self.basis_bytes + shared_part + full_part

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        state = self._init_active_state(batch_size, device=device, dtype=dtype)
        state["basis_U"] = torch.zeros(
            (batch_size, self.key_dim, self.subspace_rank), device=device, dtype=dtype
        )
        state["slot_coords"] = torch.zeros(
            (batch_size, self.num_shared_slots, self.subspace_rank),
            device=device,
            dtype=self.coord_dtype,
        )
        if self.num_full_slots > 0:
            state["full_res"] = torch.zeros(
                (batch_size, self.num_full_slots, self.key_dim),
                device=device,
                dtype=self.coord_dtype,
            )
            state["full_owner"] = torch.full(
                (batch_size, self.num_full_slots),
                _EMPTY_OWNER,
                device=device,
                dtype=torch.uint8,
            )
        return state

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        dtype = state["w_active"].dtype
        coords_f32 = state["slot_coords"].to(dtype=dtype)
        recon = torch.einsum("bdr,bkr->bkd", state["basis_U"], coords_f32)  # (B, K, d)
        if self.num_full_slots == 0 or self.num_shared_slots == 0:
            return recon

        full_res = state["full_res"].to(dtype=dtype)  # (B, F, d)
        owner = state["full_owner"].to(torch.long)  # (B, F)
        K = self.num_shared_slots
        valid_f = owner < K  # (B, F)
        oh = F.one_hot(owner.clamp(min=0, max=K - 1), num_classes=K).to(dtype)  # (B, F, K)
        oh = oh * valid_f.to(dtype).unsqueeze(-1)
        res_add = torch.einsum("bfk,bfd->bkd", oh, full_res)
        return recon + res_add

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        B = w_to_park.shape[0]
        device, dtype = w_to_park.device, w_to_park.dtype
        zero_idx = torch.zeros((B,), device=device, dtype=torch.int64)
        zero_bool = torch.zeros((B,), device=device, dtype=torch.bool)
        if self.num_shared_slots == 0 or not bool(do_park.any().item()):
            return state, zero_idx, zero_bool

        slot_w_recon = self._reconstruct_slots(state)
        slot_valid = state["slot_valid"]
        slot_meta = state["slot_meta"]
        K = self.num_shared_slots
        r = self.subspace_rank
        F_slots = self.num_full_slots

        target_idx, is_dup = self._select_park_slot(
            slot_w_recon, slot_valid > 0, slot_meta[:, :, 0], w_to_park, protected_slot
        )
        write_flag = do_park & ((~is_dup) | (not self.readonly_dormant))
        oh_bool = F.one_hot(target_idx, num_classes=K).to(torch.bool)

        basis_U_new = state["basis_U"].clone()
        coords_f32 = state["slot_coords"].to(dtype=dtype).clone()
        full_res_f32 = (
            state["full_res"].to(dtype=dtype).clone() if F_slots > 0 else None
        )
        full_owner_new = state["full_owner"].clone() if F_slots > 0 else None

        if bool(write_flag.any().item()):
            # 1. Update shared basis U (Gram-Schmidt while columns empty, then online PCA)
            col_norms = torch.linalg.vector_norm(basis_U_new, dim=1)
            col_empty = col_norms < 1e-4
            has_empty_col = col_empty.any(dim=-1)
            first_empty_col = col_empty.to(torch.int64).argmax(dim=-1)

            proj = torch.einsum("bdr,bd->br", basis_U_new, w_to_park)
            w_perp = w_to_park - torch.einsum("bdr,br->bd", basis_U_new, proj)
            perp_norm = torch.linalg.vector_norm(w_perp, dim=-1, keepdim=True)
            do_gs = write_flag & has_empty_col & (perp_norm.squeeze(-1) > 1e-4)

            if bool(do_gs.any().item()):
                u_unit = w_perp / perp_norm.clamp(min=_EPS)
                col_oh = F.one_hot(first_empty_col, num_classes=r).to(dtype)
                gs_mask = (col_oh * do_gs.to(dtype).unsqueeze(-1)).unsqueeze(1)
                basis_U_new = basis_U_new * (1.0 - gs_mask) + u_unit.unsqueeze(-1) * gs_mask

            do_pca = write_flag & (~has_empty_col)
            if bool(do_pca.any().item()):
                idx_pca = torch.nonzero(do_pca, as_tuple=False).squeeze(-1)
                w_old_sub = slot_w_recon[idx_pca]  # (Bp, K, d) includes existing full_res!
                v_sub = (slot_valid[idx_pca] > 0).to(dtype).unsqueeze(-1)
                t_sub = target_idx[idx_pca]
                oh_sub = F.one_hot(t_sub, num_classes=K).to(dtype).unsqueeze(-1)
                w_new_sub = w_to_park[idx_pca]

                w_bank = w_old_sub * (1.0 - oh_sub) * v_sub + w_new_sub.unsqueeze(1) * oh_sub
                eye_d = torch.eye(self.key_dim, device=device, dtype=dtype).unsqueeze(0)
                scatter = torch.einsum("bkd,bke->bde", w_bank, w_bank) + 1e-6 * eye_d
                _, evecs = torch.linalg.eigh(scatter)
                U_pca = evecs[:, :, -r:].contiguous()
                basis_U_new[idx_pca] = U_pca

                coords_reproj = torch.einsum("bdr,bkd->bkr", U_pca, w_old_sub)
                coords_f32[idx_pca] = coords_reproj * v_sub

                # Keep any existing full-residual slots exact under the rotated U_pca!
                if F_slots > 0 and full_res_f32 is not None and full_owner_new is not None:
                    w_proj_sub = torch.einsum("bdr,bkr->bkd", U_pca, coords_f32[idx_pca])
                    res_all_sub = w_old_sub - w_proj_sub  # (Bp, K, d)
                    own_sub = full_owner_new[idx_pca].to(torch.long)  # (Bp, F)
                    valid_own = own_sub < K
                    clamped_own = own_sub.clamp(min=0, max=K - 1)
                    b_sub = torch.arange(idx_pca.shape[0], device=device).unsqueeze(1)
                    gathered_res = res_all_sub[b_sub, clamped_own]  # (Bp, F, d)
                    full_res_f32[idx_pca] = torch.where(
                        valid_own.unsqueeze(-1), gathered_res, torch.zeros_like(gathered_res)
                    )

            # 2. Write shared coordinates of w_to_park into target_idx
            c_park = torch.einsum("bdr,bd->br", basis_U_new, w_to_park)
            write_mask = (oh_bool & write_flag.unsqueeze(-1)).unsqueeze(-1)
            coords_f32 = torch.where(
                write_mask, c_park.unsqueeze(1).expand(-1, K, -1), coords_f32
            )

            # 3. Allocate a full-residual slot if residual norm beats smallest existing full slot
            if F_slots > 0 and full_res_f32 is not None and full_owner_new is not None:
                w_park_proj = torch.einsum("bdr,br->bd", basis_U_new, c_park)
                r_new = w_to_park - w_park_proj  # (B, d)
                r_new_norm = torch.linalg.vector_norm(r_new, dim=-1)  # (B,)

                # First free any full slot previously owned by target_idx (since target_idx was overwritten)
                same_owner = (full_owner_new.to(torch.long) == target_idx.unsqueeze(-1)) & write_flag.unsqueeze(-1)
                full_owner_new = torch.where(
                    same_owner,
                    torch.full_like(full_owner_new, _EMPTY_OWNER),
                    full_owner_new,
                )
                full_res_f32 = torch.where(
                    same_owner.unsqueeze(-1), torch.zeros_like(full_res_f32), full_res_f32
                )

                # Pick empty full slot first, else smallest existing residual norm
                is_empty_f = full_owner_new == _EMPTY_OWNER  # (B, F)
                has_empty_f = is_empty_f.any(dim=-1)
                empty_f_idx = is_empty_f.to(torch.int64).argmax(dim=-1)

                existing_norms = torch.linalg.vector_norm(full_res_f32, dim=-1)  # (B, F)
                min_norm, min_f_idx = existing_norms.min(dim=-1)

                cand_f_idx = torch.where(has_empty_f, empty_f_idx, min_f_idx)
                worth_storing = write_flag & (r_new_norm > 1e-4) & (
                    has_empty_f | (r_new_norm > min_norm)
                )

                oh_f = F.one_hot(cand_f_idx, num_classes=F_slots).to(torch.bool)
                assign_f = oh_f & worth_storing.unsqueeze(-1)
                full_res_f32 = torch.where(
                    assign_f.unsqueeze(-1),
                    r_new.unsqueeze(1).expand(-1, F_slots, -1),
                    full_res_f32,
                )
                t_u8 = target_idx.to(torch.uint8).unsqueeze(-1).expand(-1, F_slots)
                full_owner_new = torch.where(assign_f, t_u8, full_owner_new)

        valid_new, meta_new = self._update_slot_flags_and_meta(
            slot_valid, slot_meta, target_idx, obs_count, do_park, is_dup, write_flag
        )
        out = dict(state)
        out["basis_U"] = basis_U_new.contiguous()
        out["slot_coords"] = coords_f32.to(dtype=self.coord_dtype).contiguous()
        out["slot_valid"] = valid_new
        out["slot_meta"] = meta_new
        if F_slots > 0 and full_res_f32 is not None and full_owner_new is not None:
            out["full_res"] = full_res_f32.to(dtype=self.coord_dtype).contiguous()
            out["full_owner"] = full_owner_new.contiguous()
        return out, target_idx, write_flag

    def _erase_slot_mask(
        self,
        state: Dict[str, torch.Tensor],
        erase_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.num_shared_slots == 0 or not bool(erase_mask.any().item()):
            return state
        out = self._clone_state(state)
        keep_f = (~erase_mask).to(out["slot_meta"].dtype)
        keep_u8 = (~erase_mask).to(torch.uint8)
        out["slot_coords"] = torch.where(
            erase_mask.unsqueeze(-1), torch.zeros_like(out["slot_coords"]), out["slot_coords"]
        ).contiguous()
        out["slot_valid"] = (out["slot_valid"] * keep_u8).contiguous()
        out["slot_meta"] = (out["slot_meta"] * keep_f.unsqueeze(-1)).contiguous()
        if self.num_full_slots > 0:
            B = erase_mask.shape[0]
            K = self.num_shared_slots
            owner = out["full_owner"].to(torch.long)  # (B, F)
            valid_own = owner < K
            clamped = owner.clamp(min=0, max=K - 1)
            b_idx = torch.arange(B, device=erase_mask.device).unsqueeze(1)
            erased_full = valid_own & erase_mask[b_idx, clamped]
            out["full_owner"] = torch.where(
                erased_full,
                torch.full_like(out["full_owner"], _EMPTY_OWNER),
                out["full_owner"],
            ).contiguous()
            out["full_res"] = torch.where(
                erased_full.unsqueeze(-1),
                torch.zeros_like(out["full_res"]),
                out["full_res"],
            ).contiguous()
        return out


# ---------------------------------------------------------------------------
# 2. StructuredResidualBank (Relearning-Cost-Aware Residual Allocator & Controls)
# ---------------------------------------------------------------------------


class StructuredResidualBank(_BasePackedDormantBank):
    """Unified active RLS + shared coords + selective private residual bank.

    Uses the EXACT SAME active RLS learner, reactivation covariance rule, and
    causal/supplied-ID router across all ``allocation_policy`` choices so every
    performance difference comes 100% from storage allocation:

    - ``"relearning_cost"``: keeps top ``m_res`` residual coords maximizing
      marginal relearning value ``Delta V_j(H)`` (by default rule-conditioned
      via ``tau_j^2 <- max(eps_j^2, 1e-6)`` so it combines both observed residual
      energy AND return observability ``lambda_j``; pass ``use_instance_energy=False``
      or ``allocation_policy="relearning_cost_prior"`` for pure prior ``Delta V_j(H)``).
    - ``"relearning_cost_online"``: identical formula WITHOUT knowing
      ``return_lambdas`` in advance — estimates ``est_lambdas (B, d - r)`` online
      from the empirical second moment ``x_{t, j}^2`` of the first ``horizon``
      observations after previous detected switches/returns (honestly charging
      ``4 * (d - r)`` bytes in persistent state).
    - ``"energy_only"``: keeps top ``m_res`` residual coords by ``|eps_j|^2``
      (blind to ``return_lambdas``).
    - ``"store_g1"``: fixed-group control storing Group 1 (``dims [r .. r+g-1]``).
    - ``"store_g2"``: fixed-group control storing Group 2 (``dims [r+g .. d-1]``).
    - ``"rank_only"``: drops all private residuals (``m_res = 0``).

    Honest byte accounting:
    - Active RLS: ``4 * (d + cov_floats + 3)`` B
    - Per slot: ``elem * (r + m_res)`` (shared + residual values) +
      ``(m_res if 0 < m_res < d - r else 0)`` (``uint8`` residual coordinate indices) +
      ``1`` (``uint8`` valid flag) + ``12`` (``slot_meta fp32``)
    - Plus ``4 * (d - r)`` B for ``est_lambdas`` when ``allocation_policy == "relearning_cost_online"``.
    """

    VALID_POLICIES = (
        "relearning_cost",
        "relearning_cost_prior",
        "relearning_cost_online",
        "energy_only",
        "store_g1",
        "store_g2",
        "rank_only",
    )

    def __init__(
        self,
        key_dim: int = 8,
        subspace_rank: int = 4,
        num_slots: int = 6,
        m_res: Optional[int] = None,
        allocation_policy: str = "relearning_cost",
        *,
        coord_dtype: torch.dtype | str = torch.float32,
        return_lambdas: Optional[Sequence[float] | torch.Tensor] = None,
        query_vars: Optional[Sequence[float] | torch.Tensor] = None,
        horizon: int = 8,
        use_instance_energy: bool = True,
        online_ema_alpha: float = 0.20,
        online_lambda_mode: str = "return_switches",
        exact_bayes_prior: bool = True,
        **kwargs: Any,
    ) -> None:
        if allocation_policy not in self.VALID_POLICIES:
            raise ValueError(
                f"allocation_policy must be one of {self.VALID_POLICIES}; got {allocation_policy!r}"
            )
        if not (1 <= int(subspace_rank) < int(key_dim)):
            raise ValueError(
                f"subspace_rank must be in [1, key_dim-1={key_dim - 1}], got {subspace_rank}"
            )
        if online_lambda_mode not in ("return_switches", "all_switches"):
            raise ValueError(
                f"online_lambda_mode must be 'return_switches' or 'all_switches', got {online_lambda_mode!r}"
            )

        self.subspace_rank = int(subspace_rank)
        self.res_dim = int(key_dim) - self.subspace_rank
        self.allocation_policy = str(allocation_policy)
        self.coord_dtype = _resolve_coord_dtype(coord_dtype)
        self.coord_elem_bytes = 2 if self.coord_dtype == torch.float16 else 4
        self.horizon = int(horizon)
        self.use_instance_energy = (
            False if self.allocation_policy == "relearning_cost_prior" else bool(use_instance_energy)
        )
        self.online_ema_alpha = float(online_ema_alpha)
        self.online_lambda_mode = str(online_lambda_mode)

        if m_res is None:
            if self.allocation_policy == "rank_only":
                m_res_val = 0
            else:
                m_res_val = self.res_dim // 2
        else:
            m_res_val = int(m_res)
            if self.allocation_policy == "rank_only" and m_res_val != 0:
                raise ValueError(f"rank_only requires m_res=0, got {m_res_val}")
        if not (0 <= m_res_val <= self.res_dim):
            raise ValueError(f"m_res must be in [0, {self.res_dim}], got {m_res_val}")
        self.m_res = m_res_val

        super().__init__(
            key_dim=key_dim,
            num_slots=num_slots,
            exact_bayes_prior=exact_bayes_prior,
            **kwargs,
        )

        # Store return_lambdas for known-covariance policies (NOT used by online/energy/fixed!)
        if return_lambdas is None:
            self._return_lambdas_res_cpu = torch.ones((self.res_dim,), dtype=torch.float32)
        else:
            rl = (
                return_lambdas.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
                if isinstance(return_lambdas, torch.Tensor)
                else torch.tensor(list(return_lambdas), dtype=torch.float32).reshape(-1)
            )
            if rl.numel() == self.key_dim:
                rl = rl[self.subspace_rank :]
            elif rl.numel() != self.res_dim:
                raise ValueError(
                    f"return_lambdas length ({rl.numel()}) must be key_dim ({self.key_dim}) "
                    f"or res_dim ({self.res_dim})."
                )
            self._return_lambdas_res_cpu = rl.clamp(min=1e-6)

        if query_vars is None:
            self._query_vars_res_cpu = torch.ones((self.res_dim,), dtype=torch.float32)
        else:
            qv = (
                query_vars.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
                if isinstance(query_vars, torch.Tensor)
                else torch.tensor(list(query_vars), dtype=torch.float32).reshape(-1)
            )
            if qv.numel() == self.key_dim:
                qv = qv[self.subspace_rank :]
            elif qv.numel() != self.res_dim:
                raise ValueError(
                    f"query_vars length ({qv.numel()}) must be key_dim ({self.key_dim}) "
                    f"or res_dim ({self.res_dim})."
                )
            self._query_vars_res_cpu = qv.clamp(min=0.0)

    @property
    def _needs_res_idx(self) -> bool:
        return 0 < self.m_res < self.res_dim

    @property
    def _needs_online_lambdas(self) -> bool:
        return self.allocation_policy == "relearning_cost_online"

    @property
    def slot_bytes(self) -> int:
        val_bytes = (self.subspace_rank + self.m_res) * self.coord_elem_bytes
        idx_bytes = self.m_res if self._needs_res_idx else 0
        return val_bytes + idx_bytes + 1 + 12

    @property
    def online_state_bytes(self) -> int:
        return (self.res_dim * 4) if self._needs_online_lambdas else 0

    @property
    def persistent_bytes(self) -> int:
        return self.active_bytes + self.online_state_bytes + self.num_slots * self.slot_bytes

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        state = self._init_active_state(batch_size, device=device, dtype=dtype)
        state["slot_shared"] = torch.zeros(
            (batch_size, self.num_slots, self.subspace_rank),
            device=device,
            dtype=self.coord_dtype,
        )
        if self.m_res > 0:
            state["slot_res_vals"] = torch.zeros(
                (batch_size, self.num_slots, self.m_res),
                device=device,
                dtype=self.coord_dtype,
            )
        if self._needs_res_idx:
            default_idx = torch.arange(self.m_res, device=device, dtype=torch.uint8)
            state["slot_res_idx"] = (
                default_idx.view(1, 1, self.m_res)
                .expand(batch_size, self.num_slots, self.m_res)
                .contiguous()
                .clone()
            )
        if self._needs_online_lambdas:
            # Start strictly isotropic (1.0) until return/switch observations arrive
            state["est_lambdas"] = torch.ones(
                (batch_size, self.res_dim), device=device, dtype=dtype
            )
        return state

    def _slot_stored_mask(
        self, state: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        B = state["w_active"].shape[0]
        device = state["w_active"].device
        K = self.num_slots
        r = self.subspace_rank
        mask = torch.zeros((B, K, self.key_dim), device=device, dtype=torch.bool)
        mask[:, :, :r] = True
        if self.m_res == 0 or K == 0:
            return mask
        if not self._needs_res_idx:
            # m_res == res_dim -> all coordinates stored
            mask[:, :, r:] = True
            return mask
        res_idx = state["slot_res_idx"].to(torch.long)  # (B, K, m_res) in [0, res_dim-1]
        res_mask = torch.zeros((B, K, self.res_dim), device=device, dtype=torch.bool)
        res_mask.scatter_(2, res_idx, True)
        mask[:, :, r:] = res_mask
        return mask

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        dtype = state["w_active"].dtype
        device = state["w_active"].device
        shared_f32 = state["slot_shared"].to(dtype=dtype)  # (B, K, r)
        B, K, r = shared_f32.shape
        out = torch.zeros((B, K, self.key_dim), device=device, dtype=dtype)
        out[:, :, :r] = shared_f32
        if self.m_res == 0 or K == 0:
            return out
        vals_f32 = state["slot_res_vals"].to(dtype=dtype)  # (B, K, m_res)
        if not self._needs_res_idx:
            out[:, :, r:] = vals_f32
            return out
        res_idx = state["slot_res_idx"].to(torch.long)  # (B, K, m_res)
        res_full = torch.zeros((B, K, self.res_dim), device=device, dtype=dtype)
        res_full.scatter_(2, res_idx, vals_f32)
        out[:, :, r:] = res_full
        return out

    def _select_residual_indices(
        self,
        state: Dict[str, torch.Tensor],
        w_res: torch.Tensor,
        obs_count: torch.Tensor,
    ) -> torch.Tensor:
        """Select ``m_res`` residual coordinate indices in ``[0, res_dim - 1]`` -> ``(B, m_res)`` int64."""
        B = w_res.shape[0]
        device, dtype = w_res.device, w_res.dtype
        m = self.m_res
        g = self.res_dim // 2

        if self.allocation_policy == "store_g1":
            idx = torch.arange(m, device=device, dtype=torch.int64)
            return idx.unsqueeze(0).expand(B, -1)

        if self.allocation_policy == "store_g2":
            start = max(self.res_dim - m, g) if m <= self.res_dim - g else 0
            idx = torch.arange(start, start + m, device=device, dtype=torch.int64)
            return idx.unsqueeze(0).expand(B, -1)

        eps_sq = w_res.square()  # (B, res_dim)
        if self.allocation_policy == "energy_only":
            return eps_sq.topk(m, dim=-1, largest=True, sorted=True).indices

        # Relearning-cost scoring (known or online-estimated return_lambdas)
        if self.allocation_policy == "relearning_cost_online":
            lam = state["est_lambdas"].clamp(min=1e-4)  # (B, res_dim)
        else:
            lam = (
                self._return_lambdas_res_cpu.to(device=device, dtype=dtype)
                .unsqueeze(0)
                .expand(B, -1)
            )

        tau_prior = (
            self._prior_vars_cpu[self.subspace_rank :]
            .to(device=device, dtype=dtype)
            .unsqueeze(0)
            .expand(B, -1)
        )
        obs = obs_count.clamp(min=1.0).unsqueeze(-1)  # (B, 1)
        tau_mem = tau_prior / (1.0 + tau_prior * obs / self.sigma2)  # (B, res_dim)
        q_res = (
            self._query_vars_res_cpu.to(device=device, dtype=dtype)
            .unsqueeze(0)
            .expand(B, -1)
        )

        if self.use_instance_energy:
            # Rule-conditioned marginal relearning value combining |eps_j|^2 AND lambda_j
            tau_for_dv = eps_sq.clamp(min=1e-6)
        else:
            tau_for_dv = tau_prior

        scores = analytical_marginal_relearning_value(
            tau_for_dv,
            tau_mem,
            lam,
            q_res,
            noise_std=max(self.noise_std, 1e-4),
            horizon=self.horizon,
        )
        if not self.use_instance_energy:
            # Tiny deterministic tie-breaker by residual energy when lambdas are equal
            scores = scores + 1e-5 * eps_sq

        return scores.topk(m, dim=-1, largest=True, sorted=True).indices

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        B = w_to_park.shape[0]
        device = w_to_park.device
        zero_idx = torch.zeros((B,), device=device, dtype=torch.int64)
        zero_bool = torch.zeros((B,), device=device, dtype=torch.bool)
        if self.num_slots == 0 or not bool(do_park.any().item()):
            return state, zero_idx, zero_bool

        slot_w_recon = self._reconstruct_slots(state)
        slot_valid = state["slot_valid"]
        slot_meta = state["slot_meta"]
        K = self.num_slots
        r = self.subspace_rank

        target_idx, is_dup = self._select_park_slot(
            slot_w_recon, slot_valid > 0, slot_meta[:, :, 0], w_to_park, protected_slot
        )
        write_flag = do_park & ((~is_dup) | (not self.readonly_dormant))
        oh_bool = F.one_hot(target_idx, num_classes=K).to(torch.bool)
        write_mask = (oh_bool & write_flag.unsqueeze(-1)).unsqueeze(-1)

        out = dict(state)
        c_shared = w_to_park[:, :r].to(dtype=self.coord_dtype).unsqueeze(1).expand(-1, K, -1)
        out["slot_shared"] = torch.where(write_mask, c_shared, state["slot_shared"]).contiguous()

        if self.m_res > 0:
            w_res = w_to_park[:, r:]  # (B, res_dim)
            if self._needs_res_idx:
                sel_idx = self._select_residual_indices(state, w_res, obs_count)  # (B, m_res)
                sel_vals = torch.gather(w_res, 1, sel_idx)  # (B, m_res)
                sel_idx_u8 = sel_idx.to(torch.uint8).unsqueeze(1).expand(-1, K, -1)
                out["slot_res_idx"] = torch.where(
                    write_mask, sel_idx_u8, state["slot_res_idx"]
                ).contiguous()
            else:
                sel_vals = w_res
            sel_vals_c = sel_vals.to(dtype=self.coord_dtype).unsqueeze(1).expand(-1, K, -1)
            out["slot_res_vals"] = torch.where(
                write_mask, sel_vals_c, state["slot_res_vals"]
            ).contiguous()

        valid_new, meta_new = self._update_slot_flags_and_meta(
            slot_valid, slot_meta, target_idx, obs_count, do_park, is_dup, write_flag
        )
        out["slot_valid"] = valid_new
        out["slot_meta"] = meta_new
        return out, target_idx, write_flag

    def _after_step_hook(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        valid: Optional[torch.Tensor],
        do_switch: torch.Tensor,
        do_reactivate: torch.Tensor,
        run_len_next: torch.Tensor,
        active_sid_next: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if not self._needs_online_lambdas:
            return state
        # Update empirical second moment x_{t, j}^2 during the first `horizon` steps
        # after a switch (on return reactivations by default so isotropic exploration
        # does not dilute return observability).
        in_window = (run_len_next >= 1.0) & (run_len_next <= float(self.horizon))
        if self.online_lambda_mode == "return_switches":
            trig = in_window & (active_sid_next >= -0.5)
        else:
            has_any_parked = (state["slot_valid"] > 0).any(dim=-1)
            trig = in_window & has_any_parked
        if valid is not None:
            trig = trig & valid
        if not bool(trig.any().item()):
            return state

        x_res_sq = x[:, self.subspace_rank :].square()  # (B, res_dim)
        old_lam = state["est_lambdas"]
        a = self.online_ema_alpha
        new_lam = (1.0 - a) * old_lam + a * x_res_sq
        out = dict(state)
        out["est_lambdas"] = torch.where(trig.unsqueeze(-1), new_lam, old_lam).contiguous()
        return out

    @torch.no_grad()
    def adapt_online_lambdas(
        self,
        stream: Any,
        *,
        supplied_regime_ids: bool = False,
        init_est_lambdas: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Causally estimate ``est_lambdas (res_dim,)`` from a calibration stream."""
        if not self._needs_online_lambdas:
            raise ValueError(
                "adapt_online_lambdas is only valid for allocation_policy='relearning_cost_online'."
            )
        res = self.run_stream(
            stream,
            supplied_regime_ids=supplied_regime_ids,
            init_est_lambdas=init_est_lambdas,
        )
        return res.final_state["est_lambdas"].mean(dim=0).detach().clone()

    def _erase_slot_mask(
        self,
        state: Dict[str, torch.Tensor],
        erase_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.num_slots == 0 or not bool(erase_mask.any().item()):
            return state
        out = self._clone_state(state)
        keep_f = (~erase_mask).to(out["slot_meta"].dtype)
        keep_u8 = (~erase_mask).to(torch.uint8)
        out["slot_shared"] = torch.where(
            erase_mask.unsqueeze(-1), torch.zeros_like(out["slot_shared"]), out["slot_shared"]
        ).contiguous()
        if self.m_res > 0:
            out["slot_res_vals"] = torch.where(
                erase_mask.unsqueeze(-1),
                torch.zeros_like(out["slot_res_vals"]),
                out["slot_res_vals"],
            ).contiguous()
        out["slot_valid"] = (out["slot_valid"] * keep_u8).contiguous()
        out["slot_meta"] = (out["slot_meta"] * keep_f.unsqueeze(-1)).contiguous()
        return out


# ---------------------------------------------------------------------------
# 3. Review 1 Forked-State 3-Step Oracle & Negative Control Harness
# ---------------------------------------------------------------------------


def _run_fork_suffix(
    policy: _BasePackedDormantBank,
    stream: Any,
    snap_state: Dict[str, torch.Tensor],
    snap_tracker: _EvaluatorLineageTracker,
    ordinary_res: RelearningStreamResult,
    switch_steps: torch.Tensor,
    regime_ids: torch.Tensor,
    *,
    allow_step0_snap: bool = False,
    return_w_history: bool = False,
) -> RelearningStreamResult:
    """Roll out a forked state from ``switch_steps[b]`` to ``total_len[b]`` per history."""
    keys = stream.keys
    values = stream.values
    valid_mask = stream.valid_mask
    B, T, _ = keys.shape
    device = keys.device
    batch_idx = torch.arange(B, device=device)

    preds = ordinary_res.predictions.clone()
    switches = ordinary_res.switch_events.clone()
    reactivates = ordinary_res.reactivate_events.clone()
    spawns = ordinary_res.spawn_events.clone()
    parks = ordinary_res.park_events.clone()
    active_sids = ordinary_res.active_slot_ids.clone()
    w_hist = (
        ordinary_res.w_active_history.clone()
        if (return_w_history and ordinary_res.w_active_history is not None)
        else None
    )

    state = policy._clone_state(snap_state)
    tracker = snap_tracker.clone()
    max_post = int((T - switch_steps.min()).item())

    for off in range(max_post):
        t_b = switch_steps + off
        in_bounds = t_b < T
        t_clamped = t_b.clamp(max=T - 1)
        v_off = in_bounds & valid_mask[batch_idx, t_clamped]
        if not bool(v_off.any().item()):
            continue

        x_off = keys[batch_idx, t_clamped]
        y_off = values[batch_idx, t_clamped]
        if w_hist is not None:
            w_prev = state["w_active"]
            w_hist[batch_idx, t_clamped] = torch.where(
                v_off.unsqueeze(-1), w_prev, w_hist[batch_idx, t_clamped]
            )

        pred_off, state, info = policy.step(
            state,
            x_off,
            y_off,
            valid=v_off,
            allow_step0_snap=(allow_step0_snap and off == 0),
        )
        preds[batch_idx, t_clamped] = torch.where(
            v_off.unsqueeze(-1), pred_off, preds[batch_idx, t_clamped]
        )
        switches[batch_idx, t_clamped] = torch.where(
            v_off, info["switch"], switches[batch_idx, t_clamped]
        )
        reactivates[batch_idx, t_clamped] = torch.where(
            v_off, info["reactivate"], reactivates[batch_idx, t_clamped]
        )
        spawns[batch_idx, t_clamped] = torch.where(
            v_off, info["spawn"], spawns[batch_idx, t_clamped]
        )
        parks[batch_idx, t_clamped] = torch.where(
            v_off, info["park"], parks[batch_idx, t_clamped]
        )
        active_sids[batch_idx, t_clamped] = torch.where(
            v_off, info["active_slot_id"], active_sids[batch_idx, t_clamped]
        )

        rid_off = regime_ids[batch_idx, t_clamped]
        parked_rid = tracker.active_majority_regime(rid_off)
        tracker.record_park(info["park_wrote"] & v_off, info["park_slot_idx"], parked_rid)
        tracker.observe_step(rid_off, v_off, info["switch"])

    measured_bytes = state_storage_bytes(state, B)
    if measured_bytes != policy.persistent_bytes:
        raise AssertionError(
            f"Byte mismatch in forked suffix of {policy.__class__.__name__}: "
            f"measured {measured_bytes} != {policy.persistent_bytes}"
        )
    return RelearningStreamResult(
        predictions=preds,
        final_state=state,
        persistent_bytes=measured_bytes,
        switch_events=switches,
        reactivate_events=reactivates,
        spawn_events=spawns,
        park_events=parks,
        active_slot_ids=active_sids,
        slot_lineage=tracker.slot_lineage,
        w_active_history=w_hist,
    )


def _snapshot_prefix_at_switch(
    policy: _BasePackedDormantBank,
    stream: Any,
    switch_steps: torch.Tensor,
    regime_ids: torch.Tensor,
    *,
    return_w_history: bool = False,
) -> Tuple[RelearningStreamResult, Dict[str, torch.Tensor], _EvaluatorLineageTracker]:
    """Run ``ordinary`` causally while snapshotting exact state right before ``switch_steps``."""
    keys = stream.keys
    values = stream.values
    valid_mask = stream.valid_mask
    B, T, _ = keys.shape
    device, dtype = keys.device, keys.dtype

    state = policy.init_state(B, device=device, dtype=dtype)
    max_rid = int(regime_ids.max().item()) if regime_ids.numel() > 0 else 0
    tracker = _EvaluatorLineageTracker(B, policy.num_slots, max_rid, device)

    snap_state = policy._clone_state(state)
    snap_tracker = tracker.clone()

    preds = torch.empty((B, T, 1), device=device, dtype=dtype)
    switches = torch.zeros((B, T), device=device, dtype=torch.bool)
    reactivates = torch.zeros((B, T), device=device, dtype=torch.bool)
    spawns = torch.zeros((B, T), device=device, dtype=torch.bool)
    parks = torch.zeros((B, T), device=device, dtype=torch.bool)
    active_sids = torch.full((B, T), -1, device=device, dtype=torch.int64)
    w_hist = (
        torch.empty((B, T, policy.key_dim), device=device, dtype=dtype)
        if return_w_history
        else None
    )

    for t in range(T):
        v_t = valid_mask[:, t]
        at_sw = (switch_steps == t) & v_t
        if bool(at_sw.any().item()):
            for k in state:
                m = at_sw.view(B, *([1] * (state[k].ndim - 1)))
                snap_state[k] = torch.where(m, state[k], snap_state[k]).contiguous()
            snap_tracker.slot_lineage = torch.where(
                at_sw.unsqueeze(-1), tracker.slot_lineage, snap_tracker.slot_lineage
            )
            snap_tracker.active_counts = torch.where(
                at_sw.unsqueeze(-1), tracker.active_counts, snap_tracker.active_counts
            )

        if w_hist is not None:
            w_hist[:, t] = state["w_active"]

        pred_t, state, info = policy.step(state, keys[:, t], values[:, t], valid=v_t)
        preds[:, t] = pred_t
        switches[:, t] = info["switch"]
        reactivates[:, t] = info["reactivate"]
        spawns[:, t] = info["spawn"]
        parks[:, t] = info["park"]
        active_sids[:, t] = info["active_slot_id"]

        rid_t = regime_ids[:, t]
        parked_rid = tracker.active_majority_regime(rid_t)
        tracker.record_park(info["park_wrote"], info["park_slot_idx"], parked_rid)
        tracker.observe_step(rid_t, v_t, info["switch"])

    measured_bytes = state_storage_bytes(state, B)
    if measured_bytes != policy.persistent_bytes:
        raise AssertionError(
            f"Byte mismatch in {policy.__class__.__name__}: "
            f"measured {measured_bytes} != {policy.persistent_bytes}"
        )
    ordinary_res = RelearningStreamResult(
        predictions=preds,
        final_state=state,
        persistent_bytes=measured_bytes,
        switch_events=switches,
        reactivate_events=reactivates,
        spawn_events=spawns,
        park_events=parks,
        active_slot_ids=active_sids,
        slot_lineage=tracker.slot_lineage,
        w_active_history=w_hist,
    )
    return ordinary_res, snap_state, snap_tracker


@torch.no_grad()
def run_forked_phase_controls(
    policy: _BasePackedDormantBank,
    stream: Any,
    *,
    switch_step_tensor: Optional[torch.Tensor] = None,
    target_regime_ids: Optional[torch.Tensor] = None,
    return_w_history: bool = False,
) -> ForkedPhaseControlsResult:
    """Run the 5 identical-state Review 1 forked phase controls at ``t_switch``.

    1. ``ordinary``: normal causal rollout.
    2. ``t2_hint_only``: reveals ONLY switch time ``t_switch`` (parks mature active
       fit, resets active fit cold, lets causal likelihood pick slot vs new regime).
    3. ``t2_plus_true_slot``: reveals ``t_switch`` AND the exact surviving slot whose
       evaluator-only ``slot_lineage == target_regime_id`` (never fooled by near-novel
       ``D`` at distance ``0.35 < 0.45``!).
    4. ``erase_true_slot``: surgically deletes ONLY slot(s) with
       ``slot_lineage == target_regime_id`` at ``t_switch``.
    5. ``erase_unrelated_slot``: surgically deletes ONLY one valid slot with
       ``slot_lineage != target_regime_id`` at ``t_switch`` (negative specificity control).
    """
    keys = stream.keys
    B, T, _ = keys.shape
    device, dtype = keys.device, keys.dtype
    batch_idx = torch.arange(B, device=device)

    regime_ids = infer_stream_regime_ids(stream)
    if regime_ids is None:
        raise ValueError("run_forked_phase_controls requires stream with regime_ids or true_rules.")

    if switch_step_tensor is None:
        if hasattr(stream, "transition_2"):
            switch_steps = stream.transition_2.to(device=device, dtype=torch.int64)
        else:
            raise ValueError("switch_step_tensor must be provided when stream lacks transition_2.")
    else:
        switch_steps = switch_step_tensor.to(device=device, dtype=torch.int64)

    if target_regime_ids is None:
        target_rids = regime_ids[batch_idx, switch_steps.clamp(min=0, max=T - 1)]
    else:
        target_rids = target_regime_ids.to(device=device, dtype=torch.int64)

    # 1. Ordinary causal rollout + exact pre-switch snapshot
    ordinary_res, snap_state, snap_tracker = _snapshot_prefix_at_switch(
        policy, stream, switch_steps, regime_ids, return_w_history=return_w_history
    )

    K = policy.num_slots
    snap_valid = snap_state["slot_valid"] > 0  # (B, K)
    snap_lineage = snap_tracker.slot_lineage  # (B, K)
    true_match = snap_valid & (snap_lineage == target_rids.unsqueeze(-1))
    lineage_retained = true_match.any(dim=-1)
    unrelated_match = snap_valid & (snap_lineage != target_rids.unsqueeze(-1))
    has_unrelated = unrelated_match.any(dim=-1)

    # 2. Fork: t2_hint_only (reveal ONLY switch time; park mature active, reset cold, causal slot ID)
    hint_state = policy._clone_state(snap_state)
    hint_tracker = snap_tracker.clone()
    all_true = torch.ones((B,), device=device, dtype=torch.bool)
    run_len = hint_state["active_meta"][:, 0]
    do_park_hint = run_len >= float(policy.min_park_run_len)
    outgoing_rid = hint_tracker.active_majority_regime(torch.full_like(target_rids, -1))
    hint_state, p_idx_h, p_wrote_h = policy._park_into_slots(
        hint_state, hint_state["w_active"], run_len, do_park=do_park_hint
    )
    hint_tracker.record_park(p_wrote_h, p_idx_h, outgoing_rid)
    hint_tracker.reset_active_counts(all_true)

    hint_state["w_active"] = torch.zeros_like(hint_state["w_active"])
    hint_state["P_active"] = policy._init_P_cold(B, device=device, dtype=dtype)
    am_h = torch.zeros_like(hint_state["active_meta"])
    am_h[:, 2] = -1.0
    hint_state["active_meta"] = am_h.contiguous()
    if K > 0:
        sm_h = hint_state["slot_meta"].clone()
        sm_h[:, :, 1] = 0.0  # clear accumulated pre-switch slot evidences
        hint_state["slot_meta"] = sm_h.contiguous()

    t2_hint_res = _run_fork_suffix(
        policy,
        stream,
        hint_state,
        hint_tracker,
        ordinary_res,
        switch_steps,
        regime_ids,
        allow_step0_snap=True,
        return_w_history=return_w_history,
    )

    # 3. Fork: t2_plus_true_slot (reveal t_switch AND exact lineage-matched slot)
    slot_state = policy._clone_state(snap_state)
    slot_tracker = snap_tracker.clone()
    if K > 0:
        lru_s = slot_state["slot_meta"][:, :, 0]
        match_scores = torch.where(true_match, -lru_s, torch.full_like(lru_s, -1e9))
        best_true_idx = match_scores.argmax(dim=-1)
        slot_w_pre = policy._reconstruct_slots(slot_state)
        w_target = slot_w_pre[batch_idx, best_true_idx].clone()
        P_react = policy._init_P_reactivate(slot_state, best_true_idx, device, dtype)
    else:
        best_true_idx = torch.zeros((B,), device=device, dtype=torch.int64)
        w_target = torch.zeros_like(slot_state["w_active"])
        P_react = policy._init_P_cold(B, device=device, dtype=dtype)

    run_len_s = slot_state["active_meta"][:, 0]
    do_park_s = run_len_s >= float(policy.min_park_run_len)
    prot_s = torch.where(lineage_retained, best_true_idx, torch.full_like(best_true_idx, -1))
    slot_state, p_idx_s, p_wrote_s = policy._park_into_slots(
        slot_state,
        slot_state["w_active"],
        run_len_s,
        do_park=do_park_s,
        protected_slot=prot_s,
    )
    slot_tracker.record_park(p_wrote_s, p_idx_s, outgoing_rid)
    slot_tracker.reset_active_counts(all_true)

    P_cold = policy._init_P_cold(B, device=device, dtype=dtype)
    m_w = lineage_retained.unsqueeze(-1)
    m_p = lineage_retained.view(B, *([1] * (P_react.ndim - 1)))
    slot_state["w_active"] = torch.where(m_w, w_target, torch.zeros_like(w_target)).contiguous()
    slot_state["P_active"] = torch.where(m_p, P_react, P_cold).contiguous()
    am_s = torch.zeros_like(slot_state["active_meta"])
    am_s[:, 2] = torch.where(
        lineage_retained, best_true_idx.to(dtype), torch.full_like(am_s[:, 2], -1.0)
    )
    slot_state["active_meta"] = am_s.contiguous()
    if K > 0:
        sm_s = slot_state["slot_meta"].clone()
        sm_s[:, :, 1] = 0.0
        oh_s = F.one_hot(best_true_idx, num_classes=K).to(torch.bool) & lineage_retained.unsqueeze(-1)
        sm_s[:, :, 0] = torch.where(oh_s, torch.zeros_like(sm_s[:, :, 0]), sm_s[:, :, 0])
        slot_state["slot_meta"] = sm_s.contiguous()

    t2_plus_slot_res = _run_fork_suffix(
        policy,
        stream,
        slot_state,
        slot_tracker,
        ordinary_res,
        switch_steps,
        regime_ids,
        return_w_history=return_w_history,
    )

    # 4. Fork: erase_true_slot (delete ONLY slot(s) with slot_lineage == target_rids)
    et_state = policy._erase_slot_mask(snap_state, true_match)
    et_tracker = snap_tracker.clone()
    et_tracker.erase_slots(true_match)
    if K > 0 and bool(lineage_retained.any().item()):
        act_sid = et_state["active_meta"][:, 2].round().to(torch.long)
        act_erased = (act_sid >= 0) & true_match[batch_idx, act_sid.clamp(min=0, max=K - 1)]
        if bool(act_erased.any().item()):
            am_et = et_state["active_meta"].clone()
            am_et[:, 2] = torch.where(act_erased, torch.full_like(am_et[:, 2], -1.0), am_et[:, 2])
            et_state["active_meta"] = am_et.contiguous()

    erase_true_res = _run_fork_suffix(
        policy,
        stream,
        et_state,
        et_tracker,
        ordinary_res,
        switch_steps,
        regime_ids,
        return_w_history=return_w_history,
    )

    # 5. Fork: erase_unrelated_slot (delete ONLY ONE valid slot with slot_lineage != target_rids)
    if K > 0:
        unrel_idx = unrelated_match.to(torch.int64).argmax(dim=-1)
        unrel_erase_mask = F.one_hot(unrel_idx, num_classes=K).to(torch.bool) & has_unrelated.unsqueeze(-1)
    else:
        unrel_erase_mask = torch.zeros((B, 0), device=device, dtype=torch.bool)

    eu_state = policy._erase_slot_mask(snap_state, unrel_erase_mask)
    eu_tracker = snap_tracker.clone()
    eu_tracker.erase_slots(unrel_erase_mask)
    if K > 0 and bool(has_unrelated.any().item()):
        act_sid = eu_state["active_meta"][:, 2].round().to(torch.long)
        act_erased = (act_sid >= 0) & unrel_erase_mask[batch_idx, act_sid.clamp(min=0, max=K - 1)]
        if bool(act_erased.any().item()):
            am_eu = eu_state["active_meta"].clone()
            am_eu[:, 2] = torch.where(act_erased, torch.full_like(am_eu[:, 2], -1.0), am_eu[:, 2])
            eu_state["active_meta"] = am_eu.contiguous()

    erase_unrel_res = _run_fork_suffix(
        policy,
        stream,
        eu_state,
        eu_tracker,
        ordinary_res,
        switch_steps,
        regime_ids,
        return_w_history=return_w_history,
    )

    return ForkedPhaseControlsResult(
        ordinary=ordinary_res,
        t2_hint_only=t2_hint_res,
        t2_plus_true_slot=t2_plus_slot_res,
        erase_true_slot=erase_true_res,
        erase_unrelated_slot=erase_unrel_res,
        switch_steps=switch_steps,
        target_regime_ids=target_rids,
        lineage_retained_mask=lineage_retained,
        erased_true_mask=lineage_retained,
        erased_unrelated_mask=has_unrelated,
        pre_switch_slot_lineage=snap_lineage.clone(),
    )


@torch.no_grad()
def evaluate_routers_on_forked_states(
    policy: _BasePackedDormantBank,
    stream: Any,
    routers: Dict[str, Optional[Any]],
    *,
    switch_step_tensor: Optional[torch.Tensor] = None,
    return_w_history: bool = False,
) -> Dict[str, RelearningStreamResult]:
    """Evaluate multiple routers from the EXACT SAME pre-switch forked state.

    Runs ``policy`` with its current (typically default LLR) router up to
    ``switch_step_tensor``, snapshots the exact state, then branches every router
    in ``routers`` (e.g., ``None`` for default LLR, ``ValidationTunedLLRGate``,
    ``LogisticBankRouter``, ``MLPBankRouter``) identically from that snapshot.
    Restores ``policy.router`` cleanly on exit.
    """
    keys = stream.keys
    B, T, _ = keys.shape
    device = keys.device

    regime_ids = infer_stream_regime_ids(stream)
    if regime_ids is None:
        regime_ids = torch.full((B, T), -1, device=device, dtype=torch.int64)

    if switch_step_tensor is None:
        if hasattr(stream, "transition_2"):
            switch_steps = stream.transition_2.to(device=device, dtype=torch.int64)
        else:
            switch_steps = torch.zeros((B,), device=device, dtype=torch.int64)
    else:
        switch_steps = switch_step_tensor.to(device=device, dtype=torch.int64)

    base_res, snap_state, snap_tracker = _snapshot_prefix_at_switch(
        policy, stream, switch_steps, regime_ids, return_w_history=return_w_history
    )

    orig_router = policy.router
    results: Dict[str, RelearningStreamResult] = {}
    try:
        for name, rtr in routers.items():
            policy.router = rtr
            results[name] = _run_fork_suffix(
                policy,
                stream,
                snap_state,
                snap_tracker,
                base_res,
                switch_steps,
                regime_ids,
                return_w_history=return_w_history,
            )
    finally:
        policy.router = orig_router
    return results


__all__ = [
    "ROUTER_NUM_FEATURES",
    "state_storage_bytes",
    "RelearningStreamResult",
    "ForkedPhaseControlsResult",
    "infer_stream_regime_ids",
    "ValidationTunedLLRGate",
    "LogisticBankRouter",
    "MLPBankRouter",
    "train_bank_router",
    "PackedIndependentBank",
    "FP16IndependentBank",
    "RankOnlySubspaceBank",
    "HybridFullResidualBank",
    "StructuredResidualBank",
    "run_forked_phase_controls",
    "evaluate_routers_on_forked_states",
]
