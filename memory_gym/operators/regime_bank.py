"""Streaming Regime-Reactivation Memory Policies with Strict Physical Byte Accounting.

Implements six batched PyTorch streaming policies (CPU and Apple MPS FP32 safe)
plus a compact MLP router for the Regime Reactivation Study:

1. ``ForgettingRidgePolicy`` — Exponentially-weighted online RLS with packed
   symmetric covariance (single-state non-stationary baseline).
2. ``SlidingWindowRidgePolicy`` — Exact FIFO raw ``(x, y)`` buffer with exact
   closed-form ridge solve at read time.
3. ``ChangeDetectResetPolicy`` — Online RLS + prequential standardized
   squared-residual CUSUM change detector that resets on detected change (zero
   dormant bank).
4. ``DormantBankPolicy`` — Active RLS + fixed-byte dormant coefficient bank
   supporting ``mode="prior_shrinkage"`` (soft Bayesian shrinkage centered at a
   frozen dormant slot, solving ``min_w sum (x^T w - y)^2 + lambda_p ||w - w_s||^2``
   online without mutating slot ``w_s``) and ``mode="hard_switch"`` (stiff
   reactivation testing lock-in risk). Includes both mandatory causal diagnostic
   hooks: ``oracle_slot_at_t2`` (Fixed-Byte Slot Oracle) and
   ``erase_slot_a_at_t2`` (Surgical Slot-Erasure Counterfactual).
5. ``SubspaceDormantBankPolicy`` — Active RLS + online shared orthonormal basis
   ``U in R^{d x r}`` + compact ``r``-dim slot coordinates (``4*r + 16`` B/slot
   vs ``4*d + 16`` B/slot), with exact byte accounting of ``U`` and all slots.
6. ``CRPBOCPDOraclePolicy`` — Unbounded-byte Bayesian Online Changepoint
   Detection with a Chinese Restaurant Process (sticky-CRP) prior over recurring
   and fresh regimes, predicting via posterior predictive mean.
7. ``LearnedBankRouter`` — Tiny PyTorch MLP (``< 400`` parameters) mapping
   causal prequential bank evidence features to routing probabilities over
   ``{stay_active, reactivate_best_slot, spawn_new}``.

All streaming policies enforce:
- Strict prequential execution: predict ``y_hat_t`` from ``(state_{t-1}, x_t)``
  BEFORE observing ``y_t``, then update state with ``(x_t, y_t)``.
- Strict physical byte accounting: every persistent float in active weights,
  covariance (packed/dense/diag/scalar), detector metadata, basis ``U``, and
  dormant slots is stored in contiguous per-batch tensors and verified via
  ``untyped_storage().nbytes() // batch_size``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-8
_LOG_MIN_VAR = 1e-5
ROUTER_NUM_FEATURES = 8


# ---------------------------------------------------------------------------
# Physical byte accounting and symmetric triangle packing helpers
# ---------------------------------------------------------------------------


def state_storage_bytes(state: Dict[str, Any] | torch.Tensor, batch_size: int) -> int:
    """Measure exact per-history physical storage bytes of a policy state.

    Deduplicates underlying storages by data pointer (matching
    ``temporal_revision._payload_bytes``) and divides by ``batch_size``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    storages: Dict[int, int] = {}

    def _collect(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            st = obj.untyped_storage()
            storages[int(st.data_ptr())] = int(st.nbytes())
        elif isinstance(obj, dict):
            for v in obj.values():
                _collect(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _collect(v)

    _collect(state)
    total_bytes = sum(storages.values())
    if total_bytes % batch_size != 0:
        raise RuntimeError(
            f"State storage bytes ({total_bytes}) not evenly divisible by batch_size ({batch_size})."
        )
    return total_bytes // batch_size


def _make_sym_indices(dim: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute upper-triangular pack indices and flat symmetric unpack indices."""
    rows, cols = torch.triu_indices(dim, dim, offset=0)
    unpack = torch.empty((dim, dim), dtype=torch.long)
    idx = 0
    for r in range(dim):
        for c in range(r, dim):
            unpack[r, c] = idx
            unpack[c, r] = idx
            idx += 1
    return rows, cols, unpack.reshape(-1)


def _resolve_cov_mode(packed_cov: bool, cov_mode: Optional[str]) -> str:
    if cov_mode is None:
        return "packed" if packed_cov else "dense"
    if cov_mode not in ("packed", "dense", "diag", "scalar"):
        raise ValueError(
            f"cov_mode must be one of 'packed', 'dense', 'diag', 'scalar'; got {cov_mode!r}"
        )
    return cov_mode


def _cov_floats(dim: int, cov_mode: str) -> int:
    if cov_mode == "packed":
        return dim * (dim + 1) // 2
    if cov_mode == "dense":
        return dim * dim
    if cov_mode == "diag":
        return dim
    if cov_mode == "scalar":
        return 1
    raise ValueError(f"Unknown cov_mode: {cov_mode!r}")


# ---------------------------------------------------------------------------
# Unified streaming result container
# ---------------------------------------------------------------------------


@dataclass
class StreamResult:
    """Strictly prequential stream rollout outputs and causal diagnostics."""

    predictions: torch.Tensor  # (B, T, 1) pre-reveal y_hat_t
    final_state: Dict[str, torch.Tensor]
    persistent_bytes: int
    switch_events: torch.Tensor  # (B, T) bool: any switch / reset after step t
    reactivate_events: torch.Tensor  # (B, T) bool: dormant slot reactivation after step t
    spawn_events: torch.Tensor  # (B, T) bool: cold new-regime spawn / reset after step t
    park_events: torch.Tensor  # (B, T) bool: active fit parked into dormant bank
    active_slot_ids: torch.Tensor  # (B, T) int64: active slot id before step t (-1 if none)
    erased_slot_a_mask: Optional[torch.Tensor] = None  # (B,) bool
    oracle_matched_a_mask: Optional[torch.Tensor] = None  # (B,) bool
    router_features: Optional[torch.Tensor] = None  # (B, T, 8) float32


# ---------------------------------------------------------------------------
# Base mixin for symmetric covariance RLS operations
# ---------------------------------------------------------------------------


class _CovarianceRLSMixin:
    """Shared packed/dense/diag/scalar RLS primitives (CPU + MPS FP32 safe)."""

    key_dim: int
    cov_mode: str
    ridge: float

    def _init_sym_cache(self, key_dim: int) -> None:
        triu_r, triu_c, unpack_flat = _make_sym_indices(key_dim)
        self._triu_r_cpu = triu_r
        self._triu_c_cpu = triu_c
        self._unpack_flat_cpu = unpack_flat
        self._sym_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_sym_indices(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._sym_cache.get(device)
        if cached is None:
            cached = (
                self._triu_r_cpu.to(device),
                self._triu_c_cpu.to(device),
                self._unpack_flat_cpu.to(device),
            )
            self._sym_cache[device] = cached
        return cached

    def _pack_sym(self, P_dense: torch.Tensor) -> torch.Tensor:
        triu_r, triu_c, _ = self._get_sym_indices(P_dense.device)
        return P_dense[:, triu_r, triu_c].contiguous()

    def _unpack_sym(self, P_packed: torch.Tensor) -> torch.Tensor:
        _, _, unpack_flat = self._get_sym_indices(P_packed.device)
        batch_size = P_packed.shape[0]
        return P_packed.index_select(-1, unpack_flat).view(batch_size, self.key_dim, self.key_dim)

    def _init_P(
        self,
        batch_size: int,
        precision: float,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        inv_prec = 1.0 / float(precision)
        if self.cov_mode == "packed":
            eye = torch.eye(self.key_dim, device=device, dtype=dtype) * inv_prec
            triu_r, triu_c, _ = self._get_sym_indices(eye.device)
            p_vec = eye[triu_r, triu_c]
            return p_vec.unsqueeze(0).expand(batch_size, -1).contiguous().clone()
        if self.cov_mode == "dense":
            eye = torch.eye(self.key_dim, device=device, dtype=dtype) * inv_prec
            return eye.unsqueeze(0).expand(batch_size, -1, -1).contiguous().clone()
        if self.cov_mode == "diag":
            return torch.full((batch_size, self.key_dim), inv_prec, device=device, dtype=dtype)
        # scalar
        return torch.full((batch_size, 1), inv_prec, device=device, dtype=dtype)

    def _leverage_and_rls_update(
        self,
        w: torch.Tensor,
        P_rep: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        forgetting: float = 1.0,
        obs_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute pre-update leverage ``h = x^T P x`` and Sherman-Morrison update.

        Returns ``(w_new, P_rep_new, h_pre)`` where ``h_pre`` uses pre-update
        ``P`` (without forgetting blowup) so predictive variance is exact.
        Optional ``obs_weight`` in ``[0, 1]`` scales the observation precision
        (used for zero-byte Huber surprise gating).
        """
        y_flat = y.squeeze(-1) if y.ndim == 2 else y
        pred = (w * x).sum(dim=-1)
        err = y_flat - pred
        wt = None if obs_weight is None else obs_weight.clamp(min=0.0, max=1.0)

        if self.cov_mode in ("packed", "dense"):
            P = self._unpack_sym(P_rep) if self.cov_mode == "packed" else P_rep
            Pk_pre = torch.einsum("bij,bj->bi", P, x)
            h_pre = (x * Pk_pre).sum(dim=-1).clamp(min=0.0)

            if forgetting < 1.0:
                P_scaled = P / forgetting
                max_p = 10.0 / self.ridge
                diag_max = (
                    torch.diagonal(P_scaled, dim1=-2, dim2=-1)
                    .abs()
                    .amax(dim=-1, keepdim=True)
                    .unsqueeze(-1)
                )
                scale = torch.clamp(max_p / (diag_max + _EPS), max=1.0)
                P_scaled = P_scaled * scale
                Pk = torch.einsum("bij,bj->bi", P_scaled, x)
                h = (x * Pk).sum(dim=-1).clamp(min=0.0)
            else:
                P_scaled = P
                Pk = Pk_pre
                h = h_pre

            if wt is not None:
                K = (wt / (1.0 + wt * h)).unsqueeze(-1) * Pk
            else:
                K = Pk / (1.0 + h).unsqueeze(-1)
            w_new = w + err.unsqueeze(-1) * K
            P_new = P_scaled - torch.einsum("bi,bj->bij", K, Pk)
            P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
            P_rep_new = self._pack_sym(P_new) if self.cov_mode == "packed" else P_new.contiguous()
            return w_new, P_rep_new, h_pre

        if self.cov_mode == "diag":
            Pk_pre = P_rep * x
            h_pre = (x * Pk_pre).sum(dim=-1).clamp(min=0.0)

            if forgetting < 1.0:
                P_scaled = (P_rep / forgetting).clamp(max=10.0 / self.ridge)
                Pk = P_scaled * x
                h = (x * Pk).sum(dim=-1).clamp(min=0.0)
            else:
                P_scaled = P_rep
                Pk = Pk_pre
                h = h_pre

            if wt is not None:
                K = (wt / (1.0 + wt * h)).unsqueeze(-1) * Pk
                inv_p_new = (1.0 / P_scaled.clamp(min=1e-6)) + wt.unsqueeze(-1) * (x * x)
            else:
                K = Pk / (1.0 + h).unsqueeze(-1)
                inv_p_new = (1.0 / P_scaled.clamp(min=1e-6)) + (x * x)
            w_new = w + err.unsqueeze(-1) * K
            P_new = (1.0 / inv_p_new).clamp(min=1e-6).contiguous()
            return w_new, P_new, h_pre

        # scalar mode: P_rep has shape (B, 1) representing isotropic p ~ 1 / (lambda + n)
        x_norm2 = (x * x).sum(dim=-1, keepdim=True)  # (B, 1)
        h_pre = (P_rep * x_norm2).squeeze(-1).clamp(min=0.0)
        if forgetting < 1.0:
            P_scaled = (P_rep / forgetting).clamp(max=10.0 / self.ridge)
        else:
            P_scaled = P_rep
        h = (P_scaled * x_norm2).squeeze(-1).clamp(min=0.0)
        if wt is not None:
            K = (wt / (1.0 + wt * h)).unsqueeze(-1) * (P_scaled * x)
            inv_p_new = (1.0 / P_scaled.clamp(min=1e-6)) + wt.unsqueeze(-1) * (x_norm2 / float(self.key_dim))
        else:
            K = (P_scaled * x) / (1.0 + h).unsqueeze(-1)
            inv_p_new = (1.0 / P_scaled.clamp(min=1e-6)) + x_norm2 / float(self.key_dim)
        w_new = w + err.unsqueeze(-1) * K
        P_new = (1.0 / inv_p_new).clamp(min=1e-6).contiguous()
        return w_new, P_new, h_pre


# ---------------------------------------------------------------------------
# 1. ForgettingRidgePolicy
# ---------------------------------------------------------------------------


class ForgettingRidgePolicy(_CovarianceRLSMixin):
    """Single-state online RLS with exponential forgetting factor ``gamma``."""

    def __init__(
        self,
        key_dim: int,
        forgetting: float = 0.90,
        ridge: float = 1e-2,
        packed_cov: bool = True,
        *,
        cov_mode: Optional[str] = None,
    ) -> None:
        if key_dim < 1:
            raise ValueError(f"key_dim must be >= 1, got {key_dim}")
        if not (0.0 < float(forgetting) <= 1.0):
            raise ValueError(f"forgetting must be in (0, 1], got {forgetting}")
        if float(ridge) <= 0.0:
            raise ValueError(f"ridge must be > 0, got {ridge}")

        self.key_dim = int(key_dim)
        self.forgetting = float(forgetting)
        self.ridge = float(ridge)
        self.cov_mode = _resolve_cov_mode(packed_cov, cov_mode)
        self.packed_cov = self.cov_mode == "packed"
        self._init_sym_cache(self.key_dim)

    @property
    def persistent_bytes(self) -> int:
        return (self.key_dim + _cov_floats(self.key_dim, self.cov_mode)) * 4

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        w = torch.zeros((batch_size, self.key_dim), device=device, dtype=dtype)
        P = self._init_P(batch_size, self.ridge, device=device, dtype=dtype)
        return {"w": w, "P": P}

    def predict(self, state: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        return (state["w"] * x).sum(dim=-1, keepdim=True)

    def predict_batch(
        self, state: Dict[str, torch.Tensor], probe_keys: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("bpd,bd->bp", probe_keys, state["w"]).unsqueeze(-1)

    def probe_dormant_slot_a(
        self,
        state: Dict[str, torch.Tensor],
        probe_keys: torch.Tensor,
        rule_a: torch.Tensor,
        tol: float = 0.45,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        preds = self.predict_batch(state, probe_keys)
        dist = torch.linalg.vector_norm(state["w"] - rule_a, dim=-1)
        return preds, dist, dist <= tol

    def step(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred = self.predict(state, x)
        w_new, P_new, _ = self._leverage_and_rls_update(
            state["w"], state["P"], x, y, forgetting=self.forgetting
        )
        if valid is not None:
            v_w = valid.unsqueeze(-1)
            v_p = valid.view(valid.shape[0], *([1] * (P_new.ndim - 1)))
            w_new = torch.where(v_w, w_new, state["w"]).contiguous()
            P_new = torch.where(v_p, P_new, state["P"]).contiguous()
            pred = torch.where(v_w, pred, torch.zeros_like(pred))
        return pred, {"w": w_new, "P": P_new}

    @torch.no_grad()
    def run_stream(
        self,
        stream: Any,
        *,
        oracle_slot_at_t2: bool = False,
        erase_slot_a_at_t2: bool = False,
        return_router_features: bool = False,
    ) -> StreamResult:
        keys: torch.Tensor = stream.keys
        values: torch.Tensor = stream.values
        valid_mask: torch.Tensor = stream.valid_mask
        B, T, _ = keys.shape
        device, dtype = keys.device, keys.dtype

        state = self.init_state(B, device=device, dtype=dtype)
        preds = torch.empty((B, T, 1), device=device, dtype=dtype)
        for t in range(T):
            pred_t, state = self.step(state, keys[:, t], values[:, t], valid=valid_mask[:, t])
            preds[:, t] = pred_t

        measured_bytes = state_storage_bytes(state, B)
        if measured_bytes != self.persistent_bytes:
            raise AssertionError(
                f"Byte mismatch in ForgettingRidgePolicy: measured {measured_bytes} != {self.persistent_bytes}"
            )
        zeros_bool = torch.zeros((B, T), device=device, dtype=torch.bool)
        active_ids = torch.full((B, T), -1, device=device, dtype=torch.int64)
        return StreamResult(
            predictions=preds,
            final_state=state,
            persistent_bytes=measured_bytes,
            switch_events=zeros_bool,
            reactivate_events=zeros_bool.clone(),
            spawn_events=zeros_bool.clone(),
            park_events=zeros_bool.clone(),
            active_slot_ids=active_ids,
        )


# ---------------------------------------------------------------------------
# 2. SlidingWindowRidgePolicy
# ---------------------------------------------------------------------------


class SlidingWindowRidgePolicy:
    """Exact FIFO raw ``(x, y)`` buffer with exact ridge solve at read time."""

    def __init__(
        self,
        key_dim: int,
        max_slots: int = 16,
        ridge: float = 1e-2,
    ) -> None:
        if key_dim < 1:
            raise ValueError(f"key_dim must be >= 1, got {key_dim}")
        if max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        if float(ridge) <= 0.0:
            raise ValueError(f"ridge must be > 0, got {ridge}")

        self.key_dim = int(key_dim)
        self.max_slots = int(max_slots)
        self.ridge = float(ridge)

    @property
    def persistent_bytes(self) -> int:
        return self.max_slots * (self.key_dim + 1) * 4

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        # Zero-initialized FIFO rows contribute 0 to X^T X and X^T y, so no
        # separate valid mask or pointer bytes are needed.
        buf_x = torch.zeros((batch_size, self.max_slots, self.key_dim), device=device, dtype=dtype)
        buf_y = torch.zeros((batch_size, self.max_slots, 1), device=device, dtype=dtype)
        return {"buf_x": buf_x, "buf_y": buf_y}

    def _solve_weights(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        X = state["buf_x"]  # (B, M, d)
        Y = state["buf_y"]  # (B, M, 1)
        Xt = X.transpose(-1, -2)  # (B, d, M)
        eye = torch.eye(self.key_dim, device=X.device, dtype=X.dtype).unsqueeze(0)
        gram = torch.matmul(Xt, X) + self.ridge * eye  # (B, d, d)
        rhs = torch.matmul(Xt, Y)  # (B, d, 1)
        w = torch.linalg.solve(gram, rhs).squeeze(-1)  # (B, d)
        return w

    def predict(self, state: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        w = self._solve_weights(state)
        return (w * x).sum(dim=-1, keepdim=True)

    def predict_batch(
        self, state: Dict[str, torch.Tensor], probe_keys: torch.Tensor
    ) -> torch.Tensor:
        w = self._solve_weights(state)
        return torch.einsum("bpd,bd->bp", probe_keys, w).unsqueeze(-1)

    def probe_dormant_slot_a(
        self,
        state: Dict[str, torch.Tensor],
        probe_keys: torch.Tensor,
        rule_a: torch.Tensor,
        tol: float = 0.45,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self._solve_weights(state)
        preds = torch.einsum("bpd,bd->bp", probe_keys, w).unsqueeze(-1)
        dist = torch.linalg.vector_norm(w - rule_a, dim=-1)
        return preds, dist, dist <= tol

    def step(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred = self.predict(state, x)
        y_col = y.unsqueeze(-1) if y.ndim == 1 else y

        buf_x_old = state["buf_x"]
        buf_y_old = state["buf_y"]
        if self.max_slots == 1:
            buf_x_new = x.unsqueeze(1).contiguous()
            buf_y_new = y_col.unsqueeze(1).contiguous()
        else:
            buf_x_new = torch.cat([buf_x_old[:, 1:, :], x.unsqueeze(1)], dim=1).contiguous()
            buf_y_new = torch.cat([buf_y_old[:, 1:, :], y_col.unsqueeze(1)], dim=1).contiguous()

        if valid is not None:
            v3 = valid.view(-1, 1, 1)
            v2 = valid.unsqueeze(-1)
            buf_x_new = torch.where(v3, buf_x_new, buf_x_old).contiguous()
            buf_y_new = torch.where(v3, buf_y_new, buf_y_old).contiguous()
            pred = torch.where(v2, pred, torch.zeros_like(pred))
        return pred, {"buf_x": buf_x_new, "buf_y": buf_y_new}

    @torch.no_grad()
    def run_stream(
        self,
        stream: Any,
        *,
        oracle_slot_at_t2: bool = False,
        erase_slot_a_at_t2: bool = False,
        return_router_features: bool = False,
    ) -> StreamResult:
        keys: torch.Tensor = stream.keys
        values: torch.Tensor = stream.values
        valid_mask: torch.Tensor = stream.valid_mask
        B, T, _ = keys.shape
        device, dtype = keys.device, keys.dtype

        state = self.init_state(B, device=device, dtype=dtype)
        preds = torch.empty((B, T, 1), device=device, dtype=dtype)
        for t in range(T):
            pred_t, state = self.step(state, keys[:, t], values[:, t], valid=valid_mask[:, t])
            preds[:, t] = pred_t

        measured_bytes = state_storage_bytes(state, B)
        if measured_bytes != self.persistent_bytes:
            raise AssertionError(
                f"Byte mismatch in SlidingWindowRidgePolicy: measured {measured_bytes} != {self.persistent_bytes}"
            )
        zeros_bool = torch.zeros((B, T), device=device, dtype=torch.bool)
        active_ids = torch.full((B, T), -1, device=device, dtype=torch.int64)
        return StreamResult(
            predictions=preds,
            final_state=state,
            persistent_bytes=measured_bytes,
            switch_events=zeros_bool,
            reactivate_events=zeros_bool.clone(),
            spawn_events=zeros_bool.clone(),
            park_events=zeros_bool.clone(),
            active_slot_ids=active_ids,
        )


# ---------------------------------------------------------------------------
# 3. ChangeDetectResetPolicy
# ---------------------------------------------------------------------------


class ChangeDetectResetPolicy(_CovarianceRLSMixin):
    """Online RLS + prequential standardized squared-residual CUSUM reset."""

    def __init__(
        self,
        key_dim: int,
        ridge: float = 1e-2,
        noise_std: float = 0.35,
        cusum_threshold: float = 6.0,
        cusum_drift: float = 0.5,
        packed_cov: bool = True,
        *,
        cov_mode: Optional[str] = None,
        min_run_len: int = 4,
    ) -> None:
        if key_dim < 1:
            raise ValueError(f"key_dim must be >= 1, got {key_dim}")
        if float(ridge) <= 0.0:
            raise ValueError(f"ridge must be > 0, got {ridge}")
        if float(noise_std) < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")

        self.key_dim = int(key_dim)
        self.ridge = float(ridge)
        self.noise_std = float(noise_std)
        self.sigma2 = max(self.noise_std * self.noise_std, _LOG_MIN_VAR)
        self.cusum_threshold = float(cusum_threshold)
        self.cusum_drift = float(cusum_drift)
        self.cov_mode = _resolve_cov_mode(packed_cov, cov_mode)
        self.packed_cov = self.cov_mode == "packed"
        self.min_run_len = int(min_run_len)
        self._init_sym_cache(self.key_dim)

    @property
    def persistent_bytes(self) -> int:
        # w (d) + P (cov) + meta (cusum, run_len = 2 floats)
        return (self.key_dim + _cov_floats(self.key_dim, self.cov_mode) + 2) * 4

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        w = torch.zeros((batch_size, self.key_dim), device=device, dtype=dtype)
        P = self._init_P(batch_size, self.ridge, device=device, dtype=dtype)
        meta = torch.zeros((batch_size, 2), device=device, dtype=dtype)  # [cusum, run_len]
        return {"w": w, "P": P, "meta": meta}

    def predict(self, state: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        return (state["w"] * x).sum(dim=-1, keepdim=True)

    def predict_batch(
        self, state: Dict[str, torch.Tensor], probe_keys: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("bpd,bd->bp", probe_keys, state["w"]).unsqueeze(-1)

    def probe_dormant_slot_a(
        self,
        state: Dict[str, torch.Tensor],
        probe_keys: torch.Tensor,
        rule_a: torch.Tensor,
        tol: float = 0.45,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        preds = self.predict_batch(state, probe_keys)
        dist = torch.linalg.vector_norm(state["w"] - rule_a, dim=-1)
        return preds, dist, dist <= tol

    def step(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        w_old = state["w"]
        P_old = state["P"]
        meta_old = state["meta"]
        cusum_old = meta_old[:, 0]
        run_len_old = meta_old[:, 1]

        # 1. Pre-reveal prediction
        pred = self.predict(state, x)
        y_flat = y.squeeze(-1) if y.ndim == 2 else y

        # 2. Compute exact predictive leverage & candidate standard RLS update
        w_upd, P_upd, h_pre = self._leverage_and_rls_update(w_old, P_old, x, y_flat, forgetting=1.0)

        # 3. Standardized squared-residual Page-CUSUM with exact leverage-calibrated variance
        x_norm2 = (x * x).sum(dim=-1)
        v_new = x_norm2 / float(self.key_dim) + self.sigma2
        v_active = torch.where(
            run_len_old < 0.5,
            v_new,
            torch.full_like(v_new, self.sigma2) * (1.0 + h_pre),
        ).clamp(min=_LOG_MIN_VAR)

        sq_err = (y_flat - pred.squeeze(-1)).square()
        z2 = sq_err / v_active
        # LLR-calibrated standardized residual statistic: E[0.5*(z^2 - 1) - drift] = -drift under H0
        # Clamp single-step increment mildly? No: exact Page-CUSUM statistic, active only once mature.
        inc = 0.5 * (z2 - 1.0) - self.cusum_drift
        can_detect = run_len_old >= float(self.min_run_len)
        cusum_cand = torch.where(
            can_detect,
            (cusum_old + inc).clamp(min=0.0),
            torch.zeros_like(cusum_old),
        )
        reset_mask = can_detect & (cusum_cand >= self.cusum_threshold)
        if valid is not None:
            reset_mask = reset_mask & valid

        # 4. On detected reset, immediately incorporate current (x_t, y_t) into a fresh RLS fit
        B = x.shape[0]
        w_fresh = torch.zeros_like(w_old)
        P_fresh = self._init_P(B, self.ridge, device=x.device, dtype=x.dtype)
        w_reset, P_reset, _ = self._leverage_and_rls_update(
            w_fresh, P_fresh, x, y_flat, forgetting=1.0
        )

        r_w = reset_mask.unsqueeze(-1)
        r_p = reset_mask.view(B, *([1] * (P_upd.ndim - 1)))
        w_next = torch.where(r_w, w_reset, w_upd)
        P_next = torch.where(r_p, P_reset, P_upd)
        cusum_next = torch.where(reset_mask, torch.zeros_like(cusum_cand), cusum_cand)
        run_len_next = torch.where(reset_mask, torch.ones_like(run_len_old), run_len_old + 1.0)
        meta_next = torch.stack([cusum_next, run_len_next], dim=-1)

        if valid is not None:
            v_w = valid.unsqueeze(-1)
            v_p = valid.view(B, *([1] * (P_next.ndim - 1)))
            w_next = torch.where(v_w, w_next, w_old)
            P_next = torch.where(v_p, P_next, P_old)
            meta_next = torch.where(v_w, meta_next, meta_old)
            pred = torch.where(v_w, pred, torch.zeros_like(pred))

        return (
            pred,
            {"w": w_next.contiguous(), "P": P_next.contiguous(), "meta": meta_next.contiguous()},
            reset_mask,
        )

    @torch.no_grad()
    def run_stream(
        self,
        stream: Any,
        *,
        oracle_slot_at_t2: bool = False,
        erase_slot_a_at_t2: bool = False,
        return_router_features: bool = False,
    ) -> StreamResult:
        keys: torch.Tensor = stream.keys
        values: torch.Tensor = stream.values
        valid_mask: torch.Tensor = stream.valid_mask
        B, T, _ = keys.shape
        device, dtype = keys.device, keys.dtype

        state = self.init_state(B, device=device, dtype=dtype)
        preds = torch.empty((B, T, 1), device=device, dtype=dtype)
        resets = torch.zeros((B, T), device=device, dtype=torch.bool)
        for t in range(T):
            pred_t, state, reset_t = self.step(
                state, keys[:, t], values[:, t], valid=valid_mask[:, t]
            )
            preds[:, t] = pred_t
            resets[:, t] = reset_t

        measured_bytes = state_storage_bytes(state, B)
        if measured_bytes != self.persistent_bytes:
            raise AssertionError(
                f"Byte mismatch in ChangeDetectResetPolicy: measured {measured_bytes} != {self.persistent_bytes}"
            )
        zeros_bool = torch.zeros((B, T), device=device, dtype=torch.bool)
        active_ids = torch.full((B, T), -1, device=device, dtype=torch.int64)
        return StreamResult(
            predictions=preds,
            final_state=state,
            persistent_bytes=measured_bytes,
            switch_events=resets,
            reactivate_events=zeros_bool,
            spawn_events=resets.clone(),
            park_events=zeros_bool.clone(),
            active_slot_ids=active_ids,
        )


# ---------------------------------------------------------------------------
# 4. LearnedBankRouter (< 400 parameters)
# ---------------------------------------------------------------------------


class LearnedBankRouter(nn.Module):
    """Compact MLP router over ``{stay_active, reactivate_best_slot, spawn_new}``.

    Default configuration (``num_features=8, hidden_dim=16``) has exactly
    ``8*16 + 16 + 16*3 + 3 = 195`` parameters (strictly ``< 400``).
    """

    def __init__(self, num_features: int = ROUTER_NUM_FEATURES, hidden_dim: int = 16) -> None:
        super().__init__()
        if num_features < 1 or hidden_dim < 1:
            raise ValueError(f"num_features and hidden_dim must be >= 1, got {num_features}, {hidden_dim}")
        self.num_features = int(num_features)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.num_features, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 3),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits of shape ``(..., 3)``."""
        return self.net(features)

    def predict_probs(
        self,
        features: torch.Tensor,
        has_valid_slot: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Return routing probabilities over ``{stay, reactivate, spawn}``."""
        logits = self.forward(features) / max(float(temperature), 1e-4)
        if has_valid_slot is not None:
            mask = torch.zeros_like(logits)
            mask[..., 1] = torch.where(has_valid_slot, 0.0, -1e9)
            logits = logits + mask
        return F.softmax(logits, dim=-1)


# ---------------------------------------------------------------------------
# 5. DormantBankPolicy (Core Fixed-Byte Consolidating Memory Bank)
# ---------------------------------------------------------------------------


class DormantBankPolicy(_CovarianceRLSMixin):
    """Active RLS + fixed-byte dormant coefficient bank with causal diagnostics.

    Persistent state per history (all float32, verified against tensor storage):
    - ``w_active``: ``(B, d)`` -> ``4*d`` bytes
    - ``P_active``: packed/dense/diag/scalar covariance -> ``4*cov_floats`` bytes
    - ``active_meta``: ``(B, 3)`` ``[run_len, new_evidence, active_slot_id]`` -> ``12`` bytes
    - ``slot_w``: ``(B, K, d)`` -> ``4*K*d`` bytes
    - ``slot_meta``: ``(B, K, 4)`` ``[valid, lru_age, slot_evidence, obs_count]`` -> ``16*K`` bytes

    At ``d=8, packed_cov=True``: active state = ``188 B``, each dormant slot = ``48 B``.
    In ``cov_mode="diag"``: active state = ``76 B`` (e.g. ``K=1`` -> ``124 B``).
    In ``cov_mode="scalar"``: active state = ``48 B`` (e.g. ``K=1`` -> ``96 B``).
    """

    def __init__(
        self,
        key_dim: int,
        num_slots: int = 2,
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
        router: Optional[LearnedBankRouter] = None,
        router_temp: float = 1.0,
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
        self._init_sym_cache(self.key_dim)

    @property
    def active_bytes(self) -> int:
        return (self.key_dim + _cov_floats(self.key_dim, self.cov_mode) + 3) * 4

    @property
    def slot_bytes(self) -> int:
        return (self.key_dim + 4) * 4

    @property
    def persistent_bytes(self) -> int:
        return self.active_bytes + self.num_slots * self.slot_bytes

    def _reactivation_precision(self) -> float:
        return self.prior_strength if self.mode == "prior_shrinkage" else self.hard_switch_prior_strength

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        w_active = torch.zeros((batch_size, self.key_dim), device=device, dtype=dtype)
        P_active = self._init_P(batch_size, self.ridge, device=device, dtype=dtype)
        active_meta = torch.zeros((batch_size, 3), device=device, dtype=dtype)
        active_meta[:, 2] = -1.0  # active_slot_id = -1 (unlinked)

        slot_w = torch.zeros((batch_size, self.num_slots, self.key_dim), device=device, dtype=dtype)
        slot_meta = torch.zeros((batch_size, self.num_slots, 4), device=device, dtype=dtype)
        return {
            "w_active": w_active,
            "P_active": P_active,
            "active_meta": active_meta,
            "slot_w": slot_w,
            "slot_meta": slot_meta,
        }

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return dormant slot rule vectors of shape ``(B, K, d)``."""
        return state["slot_w"]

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
        """Probe the dormant slot closest to ``rule_a`` (for post-D slot integrity).

        Returns ``(probe_preds (B, P, 1), min_dist (B,), retained_mask (B,))``.
        If a history has no valid dormant slots, falls back to ``w_active``.
        """
        match_tol = self.oracle_match_tol if tol is None else float(tol)
        B = rule_a.shape[0]
        if self.num_slots == 0:
            preds = self.predict_batch(state, probe_keys)
            dist = torch.linalg.vector_norm(state["w_active"] - rule_a, dim=-1)
            return preds, dist, torch.zeros((B,), device=rule_a.device, dtype=torch.bool)

        slot_w = self._reconstruct_slots(state)  # (B, K, d)
        slot_valid = state["slot_meta"][:, :, 0] > 0.5  # (B, K)
        dists = torch.linalg.vector_norm(slot_w - rule_a.unsqueeze(1), dim=-1)  # (B, K)
        masked_dists = torch.where(slot_valid, dists, torch.full_like(dists, float("inf")))
        min_dist, best_idx = masked_dists.min(dim=-1)  # (B,)
        has_valid = slot_valid.any(dim=-1)

        batch_idx = torch.arange(B, device=rule_a.device)
        best_w = slot_w[batch_idx, best_idx]  # (B, d)
        eval_w = torch.where(has_valid.unsqueeze(-1), best_w, state["w_active"])
        preds = torch.einsum("bpd,bd->bp", probe_keys, eval_w).unsqueeze(-1)
        active_dist = torch.linalg.vector_norm(state["w_active"] - rule_a, dim=-1)
        final_dist = torch.where(has_valid, min_dist, active_dist)
        retained = has_valid & (min_dist <= match_tol)
        return preds, final_dist, retained

    def _clone_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in state.items()}

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Park ``w_to_park`` into dormant bank with deduplication and LRU eviction."""
        if self.num_slots == 0 or not bool(do_park.any().item()):
            return state

        slot_w = state["slot_w"]
        slot_meta = state["slot_meta"]
        B, K, _ = slot_w.shape
        device, dtype = slot_w.device, slot_w.dtype

        valid = slot_meta[:, :, 0] > 0.5  # (B, K)
        lru_age = slot_meta[:, :, 1]  # (B, K)

        # Deduplication: check if a valid slot is already within dedup_threshold
        dists = torch.linalg.vector_norm(slot_w - w_to_park.unsqueeze(1), dim=-1)  # (B, K)
        masked_dists = torch.where(valid, dists, torch.full_like(dists, float("inf")))
        min_dist, dup_idx = masked_dists.min(dim=-1)
        is_dup = valid.any(dim=-1) & (min_dist < self.dedup_threshold)

        # Target slot for new insertion: empty slot first, else largest lru_age
        # Exclude protected_slot (the slot currently being reactivated) when K > 1.
        empty = ~valid
        if protected_slot is not None and K > 1:
            prot_mask = F.one_hot(protected_slot.clamp(min=0, max=K - 1), num_classes=K).to(torch.bool)
            prot_active = (protected_slot >= 0).unsqueeze(-1)
            prot_mask = prot_mask & prot_active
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

        oh = F.one_hot(target_idx, num_classes=K).to(dtype)  # (B, K)
        park_mask = oh * do_park.to(dtype).unsqueeze(-1)  # (B, K)

        # Weight overwrite: always write on non-duplicate; on duplicate, only if mutable.
        write_w_flag = do_park & ((~is_dup) | (not self.readonly_dormant))
        write_w_mask = (oh * write_w_flag.to(dtype).unsqueeze(-1)).unsqueeze(-1)
        slot_w_new = slot_w * (1.0 - write_w_mask) + w_to_park.unsqueeze(1) * write_w_mask

        # Metadata update: valid=1, lru_age=0, slot_evidence=0 on newly inserted (keep on dup),
        # obs_count updated when weight written.
        valid_new = torch.where(park_mask > 0.5, torch.ones_like(slot_meta[:, :, 0]), slot_meta[:, :, 0])
        lru_new = torch.where(park_mask > 0.5, torch.zeros_like(lru_age), lru_age)
        new_insert_mask = (oh * (do_park & (~is_dup)).to(dtype).unsqueeze(-1)) > 0.5
        ev_new = torch.where(new_insert_mask, torch.zeros_like(slot_meta[:, :, 2]), slot_meta[:, :, 2])
        obs_new = torch.where(
            write_w_mask.squeeze(-1) > 0.5,
            obs_count.unsqueeze(1).expand(-1, K),
            slot_meta[:, :, 3],
        )
        slot_meta_new = torch.stack([valid_new, lru_new, ev_new, obs_new], dim=-1)

        out = dict(state)
        out["slot_w"] = slot_w_new.contiguous()
        out["slot_meta"] = slot_meta_new.contiguous()
        return out

    def _apply_erase_slot_a(
        self,
        state: Dict[str, torch.Tensor],
        rule_a: torch.Tensor,
        at_t2: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Surgically erase ONLY dormant slot(s) matching ``rule_a`` at ``t_2``."""
        B = rule_a.shape[0]
        erased_any = torch.zeros((B,), device=rule_a.device, dtype=torch.bool)
        if self.num_slots == 0 or not bool(at_t2.any().item()):
            return state, erased_any

        state = self._clone_state(state)
        slot_w = self._reconstruct_slots(state)  # (B, K, d)
        slot_meta = state["slot_meta"]  # (B, K, 4)
        valid = slot_meta[:, :, 0] > 0.5

        dists = torch.linalg.vector_norm(slot_w - rule_a.unsqueeze(1), dim=-1)
        match_slots = valid & (dists <= self.oracle_match_tol) & at_t2.unsqueeze(-1)
        erased_any = match_slots.any(dim=-1)

        if bool(erased_any.any().item()):
            keep = (~match_slots).to(slot_w.dtype)
            if "slot_w" in state:
                state["slot_w"] = (state["slot_w"] * keep.unsqueeze(-1)).contiguous()
            elif "slot_coords" in state:
                state["slot_coords"] = (state["slot_coords"] * keep.unsqueeze(-1)).contiguous()
            state["slot_meta"] = (slot_meta * keep.unsqueeze(-1)).contiguous()

            # If active_slot_id somehow pointed to an erased slot, unlink it cleanly.
            active_sid = state["active_meta"][:, 2].round().to(torch.long)
            K = self.num_slots
            clamped_sid = active_sid.clamp(min=0, max=K - 1)
            batch_idx = torch.arange(B, device=rule_a.device)
            active_erased = (active_sid >= 0) & match_slots[batch_idx, clamped_sid]
            if bool(active_erased.any().item()):
                am = state["active_meta"].clone()
                am[:, 2] = torch.where(active_erased, torch.full_like(am[:, 2], -1.0), am[:, 2])
                state["active_meta"] = am.contiguous()

        return state, erased_any

    def _apply_oracle_reactivate_a(
        self,
        state: Dict[str, torch.Tensor],
        rule_a: torch.Tensor,
        at_t2: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Fixed-Byte Slot Oracle: at exact ``t_2``, immediately reactivate surviving slot A."""
        B = rule_a.shape[0]
        matched_mask = torch.zeros((B,), device=rule_a.device, dtype=torch.bool)
        if self.num_slots == 0 or not bool(at_t2.any().item()):
            return state, matched_mask

        slot_w = self._reconstruct_slots(state)  # (B, K, d)
        slot_meta = state["slot_meta"]
        valid = slot_meta[:, :, 0] > 0.5
        dists = torch.linalg.vector_norm(slot_w - rule_a.unsqueeze(1), dim=-1)
        masked_dists = torch.where(valid, dists, torch.full_like(dists, float("inf")))
        min_dist, best_idx = masked_dists.min(dim=-1)
        matched_mask = at_t2 & valid.any(dim=-1) & (min_dist <= self.oracle_match_tol)

        if not bool(matched_mask.any().item()):
            return state, matched_mask

        state = self._clone_state(state)
        batch_idx = torch.arange(B, device=rule_a.device)
        # Read target slot vector BEFORE parking current active fit.
        w_target = slot_w[batch_idx, best_idx].clone()

        # Park current mature active fit (B) into a non-protected slot (if K > 1).
        run_len = state["active_meta"][:, 0]
        do_park = matched_mask & (run_len >= float(self.min_park_run_len))
        state = self._park_into_slots(
            state,
            state["w_active"],
            run_len,
            do_park=do_park,
            protected_slot=best_idx,
        )

        # Reactivate slot A with mode-appropriate prior covariance.
        P_react = self._init_P(B, self._reactivation_precision(), device=rule_a.device, dtype=rule_a.dtype)
        m_w = matched_mask.unsqueeze(-1)
        m_p = matched_mask.view(B, *([1] * (P_react.ndim - 1)))

        w_active_new = torch.where(m_w, w_target, state["w_active"]).contiguous()
        P_active_new = torch.where(m_p, P_react, state["P_active"]).contiguous()

        am = state["active_meta"].clone()
        am[:, 0] = torch.where(matched_mask, torch.zeros_like(am[:, 0]), am[:, 0])
        am[:, 1] = torch.where(matched_mask, torch.zeros_like(am[:, 1]), am[:, 1])
        am[:, 2] = torch.where(matched_mask, best_idx.to(am.dtype), am[:, 2])

        # Reset evidence on all slots for switched histories & refresh LRU of reactivated slot.
        sm = state["slot_meta"].clone()
        sm[:, :, 2] = torch.where(matched_mask.unsqueeze(-1), torch.zeros_like(sm[:, :, 2]), sm[:, :, 2])
        oh_best = F.one_hot(best_idx, num_classes=self.num_slots).to(torch.bool) & matched_mask.unsqueeze(-1)
        sm[:, :, 1] = torch.where(oh_best, torch.zeros_like(sm[:, :, 1]), sm[:, :, 1])

        state["w_active"] = w_active_new
        state["P_active"] = P_active_new
        state["active_meta"] = am.contiguous()
        state["slot_meta"] = sm.contiguous()
        return state, matched_mask

    def step(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        *,
        return_features: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Execute one strictly prequential predict-then-update step."""
        B = x.shape[0]
        device, dtype = x.device, x.dtype

        w_old = state["w_active"]
        P_old = state["P_active"]
        am_old = state["active_meta"]
        run_len_old = am_old[:, 0]
        new_ev_old = am_old[:, 1]
        active_sid_old = am_old[:, 2]
        sm_old = state["slot_meta"]

        # 1. Strict pre-reveal prediction BEFORE seeing y_t
        pred = self.predict(state, x)  # (B, 1)
        y_flat = y.squeeze(-1) if y.ndim == 2 else y

        # 2. Compute exact pre-update leverage h_pre = x^T P x (without mutating state yet)
        if self.cov_mode in ("packed", "dense"):
            P_dense = self._unpack_sym(P_old) if self.cov_mode == "packed" else P_old
            h_pre = (x * torch.einsum("bij,bj->bi", P_dense, x)).sum(dim=-1).clamp(min=0.0)
        elif self.cov_mode == "diag":
            h_pre = (x * (P_old * x)).sum(dim=-1).clamp(min=0.0)
        else:
            h_pre = (P_old.squeeze(-1) * (x * x).sum(dim=-1)).clamp(min=0.0)

        # 3. Exact prequential Gaussian log-likelihoods for {active, new_regime, dormant_1..K}
        x_norm2 = (x * x).sum(dim=-1)  # (B,)
        v_new = (x_norm2 / float(self.key_dim) + self.sigma2).clamp(min=_LOG_MIN_VAR)
        ll_new = -0.5 * (torch.log(v_new) + (y_flat * y_flat) / v_new)

        # Calibrated active predictive variance:
        # - On cold step 0: equals v_new.
        # - In diag/scalar modes, account for Wishart dof factor n / max(n - d, 1)
        #   so diagonal covariance approximations do not underestimate leverage.
        # - Cap at 3.0 * v_new so rank-deficient n < d steps never blow up log(v_active).
        is_cold_zero = (run_len_old < 0.5) & (active_sid_old < -0.5)
        if self.cov_mode in ("diag", "scalar"):
            dof_scale = (run_len_old.clamp(min=1.0) / (run_len_old - float(self.key_dim)).clamp(min=1.0)).clamp(max=4.0)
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

        # Zero-byte Huber surprise gating on mature active fit: prevents the 1-2
        # pre-detection steps after a switch from contaminating w_active before parking.
        is_mature_pre = run_len_old >= float(self.min_park_run_len)
        z_active = torch.sqrt((sq_err_active / v_active).clamp(min=0.0) + _EPS)
        huber_w = (2.5 / z_active).clamp(max=1.0).square()
        obs_weight = torch.where(is_mature_pre, huber_w, torch.ones_like(huber_w))
        w_upd, P_upd, _ = self._leverage_and_rls_update(
            w_old, P_old, x, y_flat, forgetting=1.0, obs_weight=obs_weight
        )

        # Evaluate all dormant slots
        if self.num_slots > 0:
            slot_w = self._reconstruct_slots(state)  # (B, K, d)
            slot_valid = sm_old[:, :, 0] > 0.5  # (B, K)
            slot_lru = sm_old[:, :, 1] + 1.0  # age increments by 1 on valid steps
            slot_ev_old = sm_old[:, :, 2]
            slot_obs = sm_old[:, :, 3].clamp(min=1.0)

            slot_pred = torch.einsum("bkd,bd->bk", slot_w, x)  # (B, K)
            v_slot_raw = self.sigma2 * (1.0 + x_norm2.unsqueeze(-1) / slot_obs)
            v_slot = torch.minimum(v_slot_raw, v_new.unsqueeze(-1)).clamp(min=_LOG_MIN_VAR)
            ll_slot = -0.5 * (
                torch.log(v_slot) + (y_flat.unsqueeze(-1) - slot_pred).square() / v_slot
            )
            # Mature active: compare slot against active;
            # Immature freshly-spawned fit (run_len < min_park_run_len): compare slot
            # directly against the fresh-regime prior ll_new (immune to n < d OLS variance).
            ref_ll = torch.where(is_mature_pre, ll_active, ll_new)
            step_slot_llr = ll_slot - ref_ll.unsqueeze(-1)

            # Page-CUSUM with exponential decay, masked to valid slots.
            # Do not re-trigger on the slot we are already actively using.
            K = self.num_slots
            slot_idx_grid = torch.arange(K, device=device).unsqueeze(0)  # (1, K)
            same_as_active = slot_idx_grid == active_sid_old.round().to(torch.long).unsqueeze(-1)
            elig_slot = slot_valid & (~same_as_active)

            slot_ev_cand = (self.evidence_decay * slot_ev_old + step_slot_llr).clamp(min=0.0)
            slot_ev_cand = torch.where(elig_slot, slot_ev_cand, torch.zeros_like(slot_ev_cand))

            ev_for_max = torch.where(elig_slot, slot_ev_cand, torch.full_like(slot_ev_cand, -1e9))
            best_slot_ev, best_slot_idx = ev_for_max.max(dim=-1)  # (B,)
            has_elig_slot = elig_slot.any(dim=-1)
            best_slot_ev_clean = torch.where(has_elig_slot, best_slot_ev, torch.zeros_like(best_slot_ev))

            batch_idx = torch.arange(B, device=device)
            best_step_slot_llr = torch.where(
                has_elig_slot,
                step_slot_llr[batch_idx, best_slot_idx],
                torch.zeros_like(step_new_llr),
            )
        else:
            slot_lru = sm_old[:, :, 1]
            slot_ev_cand = sm_old[:, :, 2]
            has_elig_slot = torch.zeros((B,), device=device, dtype=torch.bool)
            best_slot_ev_clean = torch.zeros((B,), device=device, dtype=dtype)
            best_slot_idx = torch.zeros((B,), device=device, dtype=torch.long)
            best_step_slot_llr = torch.zeros((B,), device=device, dtype=dtype)

        # 4. Build causal router features (if router is attached or features requested)
        router_feat: Optional[torch.Tensor] = None
        if self.router is not None or return_features:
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
        if self.router is not None:
            assert router_feat is not None
            probs = self.router.predict_probs(
                router_feat, has_valid_slot=has_elig_slot, temperature=self.router_temp
            )
            action = probs.argmax(dim=-1)
            do_reactivate = (action == 1) & has_elig_slot
            do_spawn = action == 2
        else:
            is_mature = run_len_old >= float(self.min_park_run_len)
            # Leaving an established regime requires crossing switch_threshold
            active_failed = is_mature & (
                (new_ev_cand >= self.switch_threshold)
                | (has_elig_slot & (best_slot_ev_clean >= self.switch_threshold))
            )
            # Choose dormant reactivation over cold spawn when slot beats new_regime
            direct_react = (
                active_failed
                & has_elig_slot
                & (best_slot_ev_clean >= new_ev_cand + 0.25 * self.reactivate_margin)
            )
            direct_spawn = active_failed & (~direct_react)

            # While still in an immature freshly-spawned regime (run_len < min_park_run_len),
            # allow snapping onto a dormant slot once it accumulates reactivate_margin over active.
            immature_snap = (
                (~is_mature)
                & (run_len_old >= 1.0)
                & (active_sid_old < -0.5)
                & has_elig_slot
                & (best_slot_ev_clean >= self.reactivate_margin)
            )

            do_reactivate = direct_react | immature_snap
            do_spawn = direct_spawn

        if valid is not None:
            do_reactivate = do_reactivate & valid
            do_spawn = do_spawn & valid
        do_switch = do_reactivate | do_spawn

        # 6. Prepare next dormant bank state (increment LRU age, update evidence, park if mature)
        sm_updated = torch.stack(
            [sm_old[:, :, 0], slot_lru, slot_ev_cand, sm_old[:, :, 3]], dim=-1
        )
        state_mid = dict(state)
        state_mid["slot_meta"] = sm_updated.contiguous()

        # Read target slot vector BEFORE parking (critical when K == 1!).
        if self.num_slots > 0:
            slot_w_mid = self._reconstruct_slots(state_mid)
            batch_idx = torch.arange(B, device=device)
            w_target_slot = slot_w_mid[batch_idx, best_slot_idx].clone()
        else:
            w_target_slot = torch.zeros_like(w_old)

        # Park current mature active fit into dormant bank upon switching
        do_park = do_switch & (run_len_old >= float(self.min_park_run_len))
        protected = torch.where(do_reactivate, best_slot_idx, torch.full_like(best_slot_idx, -1))
        state_parked = self._park_into_slots(
            state_mid,
            w_old,
            run_len_old,
            do_park=do_park,
            protected_slot=protected,
        )

        # If readonly_dormant=False and staying on an active_slot_id >= 0, write back w_upd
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

        # 7. Compute candidate active states for {stay, reactivate, spawn}
        # Note: on switch at step t, immediately incorporate current (x_t, y_t) into the
        # reactivated/spawned RLS fit since (x_t, y_t) already belongs to the new regime!
        P_react_init = self._init_P(B, self._reactivation_precision(), device=device, dtype=dtype)
        w_react_upd, P_react_upd, _ = self._leverage_and_rls_update(
            w_target_slot, P_react_init, x, y_flat, forgetting=1.0
        )

        w_spawn_init = torch.zeros_like(w_old)
        P_spawn_init = self._init_P(B, self.ridge, device=device, dtype=dtype)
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

        # Reset slot evidences on switched histories & refresh LRU of reactivated slot
        sm_next = state_parked["slot_meta"].clone()
        if self.num_slots > 0:
            # On cold spawn, zero slot evidences so they start fresh against the new immature fit;
            # on reactivation, zero slot evidences and refresh LRU of the reactivated slot.
            sm_next[:, :, 2] = torch.where(
                do_switch.unsqueeze(-1), torch.zeros_like(sm_next[:, :, 2]), sm_next[:, :, 2]
            )
            oh_react = (
                F.one_hot(best_slot_idx, num_classes=self.num_slots).to(torch.bool)
                & do_reactivate.unsqueeze(-1)
            )
            sm_next[:, :, 1] = torch.where(oh_react, torch.zeros_like(sm_next[:, :, 1]), sm_next[:, :, 1])

        # 8. Freeze padded steps (valid == False)
        out_state = dict(state_parked)
        out_state["w_active"] = w_next
        out_state["P_active"] = P_next
        out_state["active_meta"] = am_next
        out_state["slot_meta"] = sm_next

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

        info = {
            "switch": do_switch,
            "reactivate": do_reactivate,
            "spawn": do_spawn,
            "park": do_park,
            "active_slot_id": active_sid_old.round().to(torch.int64),
        }
        if router_feat is not None:
            info["router_features"] = router_feat
        return pred, out_state, info

    def _writeback_active_slot(
        self,
        state: Dict[str, torch.Tensor],
        w_upd: torch.Tensor,
        slot_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Mutable-slot ablation writeback (only used when ``readonly_dormant=False``)."""
        K = self.num_slots
        oh = F.one_hot(slot_idx.clamp(min=0, max=K - 1), num_classes=K).to(w_upd.dtype)
        m = (oh * mask.to(w_upd.dtype).unsqueeze(-1)).unsqueeze(-1)
        out = dict(state)
        out["slot_w"] = (state["slot_w"] * (1.0 - m) + w_upd.unsqueeze(1) * m).contiguous()
        return out

    @torch.no_grad()
    def run_stream(
        self,
        stream: Any,
        *,
        oracle_slot_at_t2: bool = False,
        erase_slot_a_at_t2: bool = False,
        return_router_features: bool = False,
    ) -> StreamResult:
        if oracle_slot_at_t2 and erase_slot_a_at_t2:
            raise ValueError("Cannot set both oracle_slot_at_t2=True and erase_slot_a_at_t2=True.")

        keys: torch.Tensor = stream.keys
        values: torch.Tensor = stream.values
        valid_mask: torch.Tensor = stream.valid_mask
        B, T, _ = keys.shape
        device, dtype = keys.device, keys.dtype

        # Evaluator-only metadata is accessed ONLY when an explicit causal hook is requested.
        t2_vec: Optional[torch.Tensor] = None
        rule_a: Optional[torch.Tensor] = None
        if oracle_slot_at_t2 or erase_slot_a_at_t2:
            t2_vec = stream.transition_2
            rule_a = stream.rule_a

        state = self.init_state(B, device=device, dtype=dtype)
        preds = torch.empty((B, T, 1), device=device, dtype=dtype)
        switches = torch.zeros((B, T), device=device, dtype=torch.bool)
        reactivates = torch.zeros((B, T), device=device, dtype=torch.bool)
        spawns = torch.zeros((B, T), device=device, dtype=torch.bool)
        parks = torch.zeros((B, T), device=device, dtype=torch.bool)
        active_sids = torch.full((B, T), -1, device=device, dtype=torch.int64)

        erased_mask = (
            torch.zeros((B,), device=device, dtype=torch.bool) if erase_slot_a_at_t2 else None
        )
        oracle_mask = (
            torch.zeros((B,), device=device, dtype=torch.bool) if oracle_slot_at_t2 else None
        )
        feat_buf = (
            torch.zeros((B, T, ROUTER_NUM_FEATURES), device=device, dtype=dtype)
            if return_router_features
            else None
        )

        for t in range(T):
            v_t = valid_mask[:, t]
            if t2_vec is not None and rule_a is not None:
                at_t2 = (t2_vec == t) & v_t
                if erase_slot_a_at_t2:
                    state, erased_t = self._apply_erase_slot_a(state, rule_a, at_t2)
                    assert erased_mask is not None
                    erased_mask = erased_mask | erased_t
                elif oracle_slot_at_t2:
                    state, matched_t = self._apply_oracle_reactivate_a(state, rule_a, at_t2)
                    assert oracle_mask is not None
                    oracle_mask = oracle_mask | matched_t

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

        measured_bytes = state_storage_bytes(state, B)
        if measured_bytes != self.persistent_bytes:
            raise AssertionError(
                f"Byte mismatch in {self.__class__.__name__}: measured {measured_bytes} != {self.persistent_bytes}"
            )
        return StreamResult(
            predictions=preds,
            final_state=state,
            persistent_bytes=measured_bytes,
            switch_events=switches,
            reactivate_events=reactivates,
            spawn_events=spawns,
            park_events=parks,
            active_slot_ids=active_sids,
            erased_slot_a_mask=erased_mask,
            oracle_matched_a_mask=oracle_mask,
            router_features=feat_buf,
        )


# ---------------------------------------------------------------------------
# 6. SubspaceDormantBankPolicy (Shared Orthonormal Basis + Compact Coords)
# ---------------------------------------------------------------------------


class SubspaceDormantBankPolicy(DormantBankPolicy):
    """Dormant bank with online shared basis ``U in R^{d x r}`` + ``r``-dim coords.

    Persistent state per history:
    - Active fit: ``w_active (4*d) + P_active (4*cov_floats) + active_meta (12)``
    - Shared basis: ``basis_U (B, d, r)`` -> ``4*d*r`` bytes
    - Dormant slots: ``slot_coords (B, K, r)`` + ``slot_meta (B, K, 4)`` -> ``(4*r + 16)*K`` bytes

    Exact theoretical break-even vs independent ``DormantBankPolicy``:
    ``K = d * r / (d - r)`` (e.g., ``K = 4.8`` for ``d=8, r=3``).
    """

    def __init__(
        self,
        key_dim: int,
        subspace_rank: int = 3,
        num_slots: int = 6,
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
        router: Optional[LearnedBankRouter] = None,
        router_temp: float = 1.0,
    ) -> None:
        if not (1 <= int(subspace_rank) <= int(key_dim)):
            raise ValueError(
                f"subspace_rank must be in [1, key_dim={key_dim}], got {subspace_rank}"
            )
        self.subspace_rank = int(subspace_rank)
        super().__init__(
            key_dim=key_dim,
            num_slots=num_slots,
            mode=mode,
            ridge=ridge,
            prior_strength=prior_strength,
            noise_std=noise_std,
            switch_threshold=switch_threshold,
            reactivate_margin=reactivate_margin,
            packed_cov=packed_cov,
            readonly_dormant=readonly_dormant,
            cov_mode=cov_mode,
            evidence_decay=evidence_decay,
            min_park_run_len=min_park_run_len,
            dedup_threshold=dedup_threshold,
            hard_switch_prior_strength=hard_switch_prior_strength,
            oracle_match_tol=oracle_match_tol,
            router=router,
            router_temp=router_temp,
        )

    @property
    def basis_bytes(self) -> int:
        return self.key_dim * self.subspace_rank * 4

    @property
    def slot_bytes(self) -> int:
        return (self.subspace_rank + 4) * 4

    @property
    def persistent_bytes(self) -> int:
        return self.active_bytes + self.basis_bytes + self.num_slots * self.slot_bytes

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        w_active = torch.zeros((batch_size, self.key_dim), device=device, dtype=dtype)
        P_active = self._init_P(batch_size, self.ridge, device=device, dtype=dtype)
        active_meta = torch.zeros((batch_size, 3), device=device, dtype=dtype)
        active_meta[:, 2] = -1.0

        basis_U = torch.zeros(
            (batch_size, self.key_dim, self.subspace_rank), device=device, dtype=dtype
        )
        slot_coords = torch.zeros(
            (batch_size, self.num_slots, self.subspace_rank), device=device, dtype=dtype
        )
        slot_meta = torch.zeros((batch_size, self.num_slots, 4), device=device, dtype=dtype)
        return {
            "w_active": w_active,
            "P_active": P_active,
            "active_meta": active_meta,
            "basis_U": basis_U,
            "slot_coords": slot_coords,
            "slot_meta": slot_meta,
        }

    def _reconstruct_slots(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.einsum("bdr,bkr->bkd", state["basis_U"], state["slot_coords"])

    def _writeback_active_slot(
        self,
        state: Dict[str, torch.Tensor],
        w_upd: torch.Tensor,
        slot_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        K = self.num_slots
        coord_upd = torch.einsum("bdr,bd->br", state["basis_U"], w_upd)
        oh = F.one_hot(slot_idx.clamp(min=0, max=K - 1), num_classes=K).to(w_upd.dtype)
        m = (oh * mask.to(w_upd.dtype).unsqueeze(-1)).unsqueeze(-1)
        out = dict(state)
        out["slot_coords"] = (
            state["slot_coords"] * (1.0 - m) + coord_upd.unsqueeze(1) * m
        ).contiguous()
        return out

    def _park_into_slots(
        self,
        state: Dict[str, torch.Tensor],
        w_to_park: torch.Tensor,
        obs_count: torch.Tensor,
        do_park: torch.Tensor,
        protected_slot: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Update shared orthonormal basis ``U`` online and store compact ``r``-dim coords."""
        if self.num_slots == 0 or not bool(do_park.any().item()):
            return state

        basis_U = state["basis_U"]  # (B, d, r)
        slot_coords = state["slot_coords"]  # (B, K, r)
        slot_meta = state["slot_meta"]  # (B, K, 4)
        B, K, r = slot_coords.shape
        device, dtype = basis_U.device, basis_U.dtype

        slot_w_recon = torch.einsum("bdr,bkr->bkd", basis_U, slot_coords)  # (B, K, d)
        valid = slot_meta[:, :, 0] > 0.5
        lru_age = slot_meta[:, :, 1]

        # Deduplication against reconstructed slots
        dists = torch.linalg.vector_norm(slot_w_recon - w_to_park.unsqueeze(1), dim=-1)
        masked_dists = torch.where(valid, dists, torch.full_like(dists, float("inf")))
        min_dist, dup_idx = masked_dists.min(dim=-1)
        is_dup = valid.any(dim=-1) & (min_dist < self.dedup_threshold)

        # Target slot selection (empty first, else LRU avoiding protected_slot when K > 1)
        empty = ~valid
        if protected_slot is not None and K > 1:
            prot_mask = F.one_hot(protected_slot.clamp(min=0, max=K - 1), num_classes=K).to(torch.bool)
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

        oh = F.one_hot(target_idx, num_classes=K).to(dtype)  # (B, K)
        write_flag = do_park & ((~is_dup) | (not self.readonly_dormant))

        # Incremental basis update for histories actually inserting/updating a rule
        basis_U_new = basis_U.clone()
        coords_new = slot_coords.clone()

        if bool(write_flag.any().item()):
            # Check which columns of U are currently empty (norm < 1e-4)
            col_norms = torch.linalg.vector_norm(basis_U, dim=1)  # (B, r)
            col_empty = col_norms < 1e-4  # (B, r)
            has_empty_col = col_empty.any(dim=-1)  # (B,)
            first_empty_col = col_empty.to(torch.int64).argmax(dim=-1)  # (B,)

            # Case 1: Gram-Schmidt insertion into the next empty basis column (exact, zero rotation!)
            proj = torch.einsum("bdr,bd->br", basis_U, w_to_park)
            w_perp = w_to_park - torch.einsum("bdr,br->bd", basis_U, proj)
            perp_norm = torch.linalg.vector_norm(w_perp, dim=-1, keepdim=True)
            do_gs = write_flag & has_empty_col & (perp_norm.squeeze(-1) > 1e-4)

            if bool(do_gs.any().item()):
                u_unit = w_perp / perp_norm.clamp(min=_EPS)  # (B, d)
                col_oh = F.one_hot(first_empty_col, num_classes=r).to(dtype)  # (B, r)
                gs_mask = (col_oh * do_gs.to(dtype).unsqueeze(-1)).unsqueeze(1)  # (B, 1, r)
                basis_U_new = basis_U_new * (1.0 - gs_mask) + u_unit.unsqueeze(-1) * gs_mask

            # Case 2: All r columns filled -> online PCA scatter refinement on valid slots + w_to_park
            do_pca = write_flag & (~has_empty_col)
            if bool(do_pca.any().item()):
                idx_pca = torch.nonzero(do_pca, as_tuple=False).squeeze(-1)
                w_old_sub = slot_w_recon[idx_pca]  # (B_p, K, d)
                v_sub = valid[idx_pca].to(dtype).unsqueeze(-1)  # (B_p, K, 1)
                t_idx_sub = target_idx[idx_pca]  # (B_p,)
                oh_sub = F.one_hot(t_idx_sub, num_classes=K).to(dtype).unsqueeze(-1)  # (B_p, K, 1)
                w_new_sub = w_to_park[idx_pca]  # (B_p, d)

                # Build post-insertion full-space bank vectors for exact top-r PCA basis
                w_bank = w_old_sub * (1.0 - oh_sub) * v_sub + w_new_sub.unsqueeze(1) * oh_sub
                eye_d = torch.eye(self.key_dim, device=device, dtype=dtype).unsqueeze(0)
                scatter = torch.einsum("bkd,bke->bde", w_bank, w_bank) + 1e-6 * eye_d
                _, evecs = torch.linalg.eigh(scatter)  # ascending eigenvalues
                U_pca = evecs[:, :, -r:].contiguous()  # (B_p, d, r) top-r orthonormal basis

                basis_U_new[idx_pca] = U_pca
                # Re-project existing valid slots into the updated basis U_pca
                coords_reproj = torch.einsum("bdr,bkd->bkr", U_pca, w_old_sub)
                coords_new[idx_pca] = coords_reproj * v_sub

            # Project w_to_park onto the updated basis_U_new and write into target_idx
            c_park = torch.einsum("bdr,bd->br", basis_U_new, w_to_park)  # (B, r)
            write_mask = (oh * write_flag.to(dtype).unsqueeze(-1)).unsqueeze(-1)  # (B, K, 1)
            coords_new = coords_new * (1.0 - write_mask) + c_park.unsqueeze(1) * write_mask

        # Metadata updates identical to DormantBankPolicy
        park_mask = (oh * do_park.to(dtype).unsqueeze(-1)) > 0.5
        valid_new = torch.where(park_mask, torch.ones_like(slot_meta[:, :, 0]), slot_meta[:, :, 0])
        lru_new = torch.where(park_mask, torch.zeros_like(lru_age), lru_age)
        new_insert_mask = (oh * (do_park & (~is_dup)).to(dtype).unsqueeze(-1)) > 0.5
        ev_new = torch.where(new_insert_mask, torch.zeros_like(slot_meta[:, :, 2]), slot_meta[:, :, 2])
        write_mask_2d = (oh * write_flag.to(dtype).unsqueeze(-1)) > 0.5
        obs_new = torch.where(write_mask_2d, obs_count.unsqueeze(1).expand(-1, K), slot_meta[:, :, 3])
        slot_meta_new = torch.stack([valid_new, lru_new, ev_new, obs_new], dim=-1)

        out = dict(state)
        out["basis_U"] = basis_U_new.contiguous()
        out["slot_coords"] = coords_new.contiguous()
        out["slot_meta"] = slot_meta_new.contiguous()
        return out


# ---------------------------------------------------------------------------
# 7. CRPBOCPDOraclePolicy (Unbounded Bayes-Optimal Ceiling)
# ---------------------------------------------------------------------------


class CRPBOCPDOraclePolicy:
    """Unbounded-byte Bayesian Online Changepoint Detection with CRP Regime Prior.

    Maintains a sticky-CRP posterior over up to ``max_hypotheses`` linear-Gaussian
    regime models ``(w_h, P_h, count_h, posterior_h)`` and predicts strictly
    prequentially via the posterior predictive mean:

        y_hat_t = sum_h p(z_t = h | D_{1:t-1}) * (x_t^T w_h).

    Prior precision per fresh regime uses exact isotropic unit-norm Bayes scaling
    ``lambda_bayes = max(ridge, key_dim * noise_std^2)``, so the marginal
    predictive variance of a fresh hypothesis is ``||x_t||^2 / d + sigma^2``.
    """

    def __init__(
        self,
        key_dim: int,
        noise_std: float = 0.35,
        hazard: float = 0.03,
        crp_alpha: float = 0.5,
        ridge: float = 1e-2,
        max_hypotheses: int = 16,
    ) -> None:
        if key_dim < 1:
            raise ValueError(f"key_dim must be >= 1, got {key_dim}")
        if float(noise_std) < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        if not (0.0 < float(hazard) < 1.0):
            raise ValueError(f"hazard must be in (0, 1), got {hazard}")
        if float(crp_alpha) <= 0.0:
            raise ValueError(f"crp_alpha must be > 0, got {crp_alpha}")
        if float(ridge) <= 0.0:
            raise ValueError(f"ridge must be > 0, got {ridge}")
        if max_hypotheses < 2:
            raise ValueError(f"max_hypotheses must be >= 2, got {max_hypotheses}")

        self.key_dim = int(key_dim)
        self.noise_std = float(noise_std)
        self.sigma2 = max(self.noise_std * self.noise_std, _LOG_MIN_VAR)
        self.hazard = float(hazard)
        self.crp_alpha = float(crp_alpha)
        self.ridge = float(ridge)
        self.max_hypotheses = int(max_hypotheses)
        # Exact isotropic unit-norm Bayes prior precision lambda = d * sigma^2
        self.prior_precision = max(self.ridge, float(self.key_dim) * self.sigma2)

    @property
    def persistent_bytes(self) -> int:
        # Per hypothesis: w (d) + P (d*d) + probs (1) + counts (1)
        H = self.max_hypotheses
        return H * (self.key_dim + self.key_dim * self.key_dim + 2) * 4

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        H = self.max_hypotheses
        d = self.key_dim
        w = torch.zeros((batch_size, H, d), device=device, dtype=dtype)
        eye = torch.eye(d, device=device, dtype=dtype) / self.prior_precision
        P = eye.view(1, 1, d, d).expand(batch_size, H, d, d).contiguous().clone()
        probs = torch.zeros((batch_size, H), device=device, dtype=dtype)
        probs[:, 0] = 1.0
        counts = torch.zeros((batch_size, H), device=device, dtype=dtype)
        return {"w": w, "P": P, "probs": probs, "counts": counts}

    def _transition_prior(self, state: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute sticky-CRP predictive prior ``p(z_t | D_{1:t-1})`` and active mask."""
        probs = state["probs"]  # (B, H)
        counts = state["counts"]  # (B, H)
        B, H = probs.shape
        device, dtype = probs.device, probs.dtype

        total_counts = counts.sum(dim=-1, keepdim=True)  # (B, 1)
        is_step0 = total_counts.squeeze(-1) < 1e-6  # (B,)

        # Occupied tables have count > 0.25 (committed); the first uncommitted slot is the open table.
        occupied = counts > 0.25  # (B, H)
        # Always keep slot 0 alive on step 0; find first non-occupied slot as open fresh table.
        unoccupied = ~occupied
        has_open = unoccupied.any(dim=-1)  # (B,)
        open_idx = unoccupied.to(torch.int64).argmax(dim=-1)  # (B,)
        open_oh = F.one_hot(open_idx, num_classes=H).to(dtype) * has_open.to(dtype).unsqueeze(-1)

        # CRP base measure over occupied tables + open fresh table
        occ_counts = torch.where(occupied, counts, torch.zeros_like(counts))
        occ_sum = occ_counts.sum(dim=-1, keepdim=True)
        denom = occ_sum + self.crp_alpha * has_open.to(dtype).unsqueeze(-1)
        crp_base = (occ_counts + self.crp_alpha * open_oh) / denom.clamp(min=_EPS)

        # Sticky transition: (1 - hazard) * stay + hazard * CRP_base
        active_mask = occupied | (open_oh > 0.5) | (probs > 1e-6)
        prior_general = (1.0 - self.hazard) * probs + self.hazard * crp_base
        prior_general = torch.where(active_mask, prior_general, torch.zeros_like(prior_general))
        prior_general = prior_general / prior_general.sum(dim=-1, keepdim=True).clamp(min=_EPS)

        # On step 0, all mass is on slot 0 (fresh prior)
        step0_prior = torch.zeros_like(probs)
        step0_prior[:, 0] = 1.0
        step0_mask = torch.zeros_like(active_mask)
        step0_mask[:, 0] = True

        prior = torch.where(is_step0.unsqueeze(-1), step0_prior, prior_general)
        mask = torch.where(is_step0.unsqueeze(-1), step0_mask, active_mask)
        return prior, mask

    def predict(self, state: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        prior, _ = self._transition_prior(state)  # (B, H)
        mus = torch.einsum("bhd,bd->bh", state["w"], x)  # (B, H)
        return (prior * mus).sum(dim=-1, keepdim=True)

    def predict_batch(
        self, state: Dict[str, torch.Tensor], probe_keys: torch.Tensor
    ) -> torch.Tensor:
        w_mix = torch.einsum("bh,bhd->bd", state["probs"], state["w"])
        return torch.einsum("bpd,bd->bp", probe_keys, w_mix).unsqueeze(-1)

    def probe_dormant_slot_a(
        self,
        state: Dict[str, torch.Tensor],
        probe_keys: torch.Tensor,
        rule_a: torch.Tensor,
        tol: float = 0.45,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = rule_a.shape[0]
        occupied = state["counts"] > 0.5
        dists = torch.linalg.vector_norm(state["w"] - rule_a.unsqueeze(1), dim=-1)
        masked = torch.where(occupied, dists, torch.full_like(dists, float("inf")))
        min_dist, best_idx = masked.min(dim=-1)
        has_occ = occupied.any(dim=-1)
        batch_idx = torch.arange(B, device=rule_a.device)
        best_w = state["w"][batch_idx, best_idx]
        w_mix = torch.einsum("bh,bhd->bd", state["probs"], state["w"])
        eval_w = torch.where(has_occ.unsqueeze(-1), best_w, w_mix)
        preds = torch.einsum("bpd,bd->bp", probe_keys, eval_w).unsqueeze(-1)
        mix_dist = torch.linalg.vector_norm(w_mix - rule_a, dim=-1)
        final_dist = torch.where(has_occ, min_dist, mix_dist)
        return preds, final_dist, has_occ & (min_dist <= tol)

    def step(
        self,
        state: Dict[str, torch.Tensor],
        x: torch.Tensor,
        y: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        w_old = state["w"]  # (B, H, d)
        P_old = state["P"]  # (B, H, d, d)
        probs_old = state["probs"]  # (B, H)
        counts_old = state["counts"]  # (B, H)
        B, H, _ = w_old.shape
        device, dtype = x.device, x.dtype

        # 1. Sticky-CRP transition prior and strict pre-reveal prediction
        prior, active_mask = self._transition_prior(state)  # (B, H)
        mus = torch.einsum("bhd,bd->bh", w_old, x)  # (B, H)
        pred = (prior * mus).sum(dim=-1, keepdim=True)  # (B, 1)

        # 2. Exact per-hypothesis Gaussian log-likelihood
        y_flat = y.squeeze(-1) if y.ndim == 2 else y
        Px = torch.einsum("bhij,bj->bhi", P_old, x)  # (B, H, d)
        h_quad = (Px * x.unsqueeze(1)).sum(dim=-1).clamp(min=0.0)  # (B, H)
        v_pred = (self.sigma2 * (1.0 + h_quad)).clamp(min=_LOG_MIN_VAR)  # (B, H)

        err = y_flat.unsqueeze(-1) - mus  # (B, H)
        log_lik = -0.5 * (torch.log(v_pred) + (err * err) / v_pred)

        # 3. Log-sum-exp stabilized posterior update
        log_prior = torch.log(prior.clamp(min=1e-30))
        log_post = torch.where(active_mask, log_prior + log_lik, torch.full_like(log_lik, -1e9))
        probs_new = F.softmax(log_post, dim=-1)
        probs_new = torch.where(active_mask, probs_new, torch.zeros_like(probs_new))
        probs_new = probs_new / probs_new.sum(dim=-1, keepdim=True).clamp(min=_EPS)

        # 4. Responsibility-weighted exact Sherman-Morrison update per hypothesis
        # Avoid tiny floating noise polluting dormant hypotheses: gate weights < 1e-4 to 0.
        resp = torch.where(probs_new >= 1e-4, probs_new, torch.zeros_like(probs_new))  # (B, H)
        denom = 1.0 + resp * h_quad  # (B, H)
        K_gain = (resp / denom).unsqueeze(-1) * Px  # (B, H, d)
        w_new = w_old + err.unsqueeze(-1) * K_gain
        P_new = P_old - torch.einsum("bhi,bhj->bhij", K_gain, Px)
        P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
        counts_new = counts_old + resp

        # Diagnostics: MAP hypothesis transitions
        prev_map = probs_old.argmax(dim=-1)
        new_map = probs_new.argmax(dim=-1)
        switched = (new_map != prev_map) & (counts_old.sum(dim=-1) > 0.5)
        batch_idx = torch.arange(B, device=device)
        was_occupied = counts_old[batch_idx, new_map] > 0.5
        reactivated = switched & was_occupied
        spawned = switched & (~was_occupied)

        if valid is not None:
            v1 = valid.unsqueeze(-1)
            v2 = valid.view(B, 1, 1)
            v3 = valid.view(B, 1, 1, 1)
            pred = torch.where(v1, pred, torch.zeros_like(pred))
            w_new = torch.where(v2, w_new, w_old)
            P_new = torch.where(v3, P_new, P_old)
            probs_new = torch.where(v1, probs_new, probs_old)
            counts_new = torch.where(v1, counts_new, counts_old)
            switched = switched & valid
            reactivated = reactivated & valid
            spawned = spawned & valid

        next_state = {
            "w": w_new.contiguous(),
            "P": P_new.contiguous(),
            "probs": probs_new.contiguous(),
            "counts": counts_new.contiguous(),
        }
        info = {
            "switch": switched,
            "reactivate": reactivated,
            "spawn": spawned,
            "active_slot_id": prev_map,
        }
        return pred, next_state, info

    @torch.no_grad()
    def run_stream(
        self,
        stream: Any,
        *,
        oracle_slot_at_t2: bool = False,
        erase_slot_a_at_t2: bool = False,
        return_router_features: bool = False,
    ) -> StreamResult:
        keys: torch.Tensor = stream.keys
        values: torch.Tensor = stream.values
        valid_mask: torch.Tensor = stream.valid_mask
        B, T, _ = keys.shape
        device, dtype = keys.device, keys.dtype

        state = self.init_state(B, device=device, dtype=dtype)
        preds = torch.empty((B, T, 1), device=device, dtype=dtype)
        switches = torch.zeros((B, T), device=device, dtype=torch.bool)
        reactivates = torch.zeros((B, T), device=device, dtype=torch.bool)
        spawns = torch.zeros((B, T), device=device, dtype=torch.bool)
        active_sids = torch.full((B, T), -1, device=device, dtype=torch.int64)

        for t in range(T):
            pred_t, state, info = self.step(
                state, keys[:, t], values[:, t], valid=valid_mask[:, t]
            )
            preds[:, t] = pred_t
            switches[:, t] = info["switch"]
            reactivates[:, t] = info["reactivate"]
            spawns[:, t] = info["spawn"]
            active_sids[:, t] = info["active_slot_id"]

        measured_bytes = state_storage_bytes(state, B)
        if measured_bytes != self.persistent_bytes:
            raise AssertionError(
                f"Byte mismatch in CRPBOCPDOraclePolicy: measured {measured_bytes} != {self.persistent_bytes}"
            )
        return StreamResult(
            predictions=preds,
            final_state=state,
            persistent_bytes=measured_bytes,
            switch_events=switches,
            reactivate_events=reactivates,
            spawn_events=spawns,
            park_events=torch.zeros((B, T), device=device, dtype=torch.bool),
            active_slot_ids=active_sids,
        )


__all__ = [
    "ROUTER_NUM_FEATURES",
    "StreamResult",
    "state_storage_bytes",
    "ForgettingRidgePolicy",
    "SlidingWindowRidgePolicy",
    "ChangeDetectResetPolicy",
    "DormantBankPolicy",
    "SubspaceDormantBankPolicy",
    "CRPBOCPDOraclePolicy",
    "LearnedBankRouter",
]
