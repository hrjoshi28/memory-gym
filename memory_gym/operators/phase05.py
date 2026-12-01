"""Phase 05 Frontier Memory Operators.

Implements five survey-grounded frontier memory operators adhering to the
5-operation unified memory taxonomy (Representation, Update, Access, Readout,
Integration), device-agnostic FP32-safe execution (CPU / MPS / CUDA), and
honest state_floats / FLOP accounting:

1. OnlineRidgeRegressionMemory — Exact online Test-Time Ridge Regression (RLS)
   with optional exponential forgetting for non-stationary rule shifts (M8).
2. DecoupledEraseWriteMemory — Gated DeltaNet-2 / EDA decoupled erase-write
   memory with Gram-whitened biorthogonal erase/write addresses and optional
   learnable erase projection for Track 2.
3. MultiTimescaleSSMMemory — Multi-timescale selective state-space memory with
   log-spaced retention half-lives and energy-aware timescale routing.
4. TTTNonlinearEpisodicMemory — Level-4 Test-Time Training residual MLP with
   explicit manual Huber-loss backprop + drift-corrected episodic residual slots.
5. SparseMemoryMoE — Level-3 Sparse-Write / Sparse-Read hybrid Memory-MoE
   combining bounded softmax lookup, online ridge regression, and multi-timescale SSM.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from memory_gym.core import MemoryOperator, OperatorSpec

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _inv_sigmoid(p: float) -> float:
    clamped = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(clamped / (1.0 - clamped))


def _gelu_and_grad(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GELU activation and derivative (MPS/CUDA/CPU FP32-safe)."""
    erf_term = torch.erf(z / _SQRT_2)
    cdf = 0.5 * (1.0 + erf_term)
    pdf = _INV_SQRT_2PI * torch.exp(-0.5 * z * z)
    return z * cdf, cdf + z * pdf


class OnlineRidgeRegressionMemory(MemoryOperator):
    """Exact Online Test-Time Ridge Regression (Sherman-Morrison RLS).

    Maintains the closed-form ridge regressor:
        A_t = V_t K_t^T (K_t K_t^T + lambda I)^{-1}
    via online Sherman-Morrison updates to inverse covariance P_t, with
    optional exponential forgetting gamma in (0, 1] for non-stationary
    rule shifts (M8).
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        rls_ridge: float = 1e-2,
        forgetting_factor: float = 1.0,
        use_bias: bool = False,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        if float(rls_ridge) <= 0.0:
            raise ValueError(f"rls_ridge must be > 0, got {rls_ridge}")
        if not (0.0 < float(forgetting_factor) <= 1.0):
            raise ValueError(f"forgetting_factor must be in (0, 1], got {forgetting_factor}")
        self.rls_ridge = float(rls_ridge)
        self.forgetting_factor = float(forgetting_factor)
        self.use_bias = bool(use_bias)
        self.aug_dim = self.key_dim + (1 if self.use_bias else 0)

    @property
    def spec(self) -> OperatorSpec:
        name = "online_ridge_regression" if self.forgetting_factor >= 0.999 else "online_ridge_forgetting"
        return OperatorSpec(
            name=name,
            family="ridge_regression",
            decoupled_kv=True,
            fixed_state_size=True,
            description=(
                f"Online Test-Time Ridge Regression (lambda={self.rls_ridge}, "
                f"gamma={self.forgetting_factor}, bias={self.use_bias})"
            ),
            has_bias=self.use_bias,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_bias:
            return x
        ones = torch.ones((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
        return torch.cat([x, ones], dim=-1)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        A = torch.zeros((batch_size, self.value_dim, self.aug_dim), device=device, dtype=dtype)
        eye = torch.eye(self.aug_dim, device=device, dtype=dtype)
        P = (eye / self.rls_ridge).unsqueeze(0).expand(batch_size, -1, -1).clone()
        return {"A": A, "P": P}

    def update(
        self,
        state: Dict[str, torch.Tensor],
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        A = state["A"]
        P = state["P"]
        k_aug = self._augment(key)

        if self.forgetting_factor < 1.0:
            P_scaled = P / self.forgetting_factor
            # Soft norm guard against nullspace blowup on very long rank-deficient streams
            max_p = 10.0 / self.rls_ridge
            diag_max = torch.diagonal(P_scaled, dim1=-2, dim2=-1).abs().amax(dim=-1, keepdim=True).unsqueeze(-1)
            scale = torch.clamp(max_p / (diag_max + 1e-8), max=1.0)
            P_scaled = P_scaled * scale
        else:
            P_scaled = P

        Pk = torch.einsum("bij,bj->bi", P_scaled, k_aug)
        h = (k_aug * Pk).sum(dim=-1)
        K = Pk / (1.0 + h).unsqueeze(-1)

        pred = torch.einsum("bva,ba->bv", A, k_aug)
        err = value - pred
        A_new = A + torch.einsum("bv,ba->bva", err, K)
        P_new = P_scaled - torch.einsum("bi,bj->bij", K, Pk)
        P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
        return {"A": A_new, "P": P_new}

    def access(self, state: Dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        return state["A"]

    def readout(self, candidates: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        q_aug = self._augment(query)
        return torch.einsum("bva,ba->bv", candidates, q_aug)

    def integrate(self, readout_vec: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return readout_vec

    def retrieve(self, state: Dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        return self.integrate(self.readout(self.access(state, query), query), query)

    def retrieve_batch(self, state: Dict[str, torch.Tensor], query_keys: torch.Tensor) -> torch.Tensor:
        q_aug = self._augment(query_keys)
        return torch.matmul(q_aug, state["A"].transpose(-1, -2))

    def state_floats(self, state: Dict[str, torch.Tensor], num_writes: int) -> int:
        return self.value_dim * self.aug_dim + self.aug_dim * self.aug_dim

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        d_a = self.aug_dim
        write_flops = int(num_writes) * (4 * self.value_dim * d_a + 4 * d_a * d_a + 2 * d_a)
        read_flops = int(num_queries) * (2 * self.value_dim * d_a)
        return write_flops, read_flops


class DecoupledEraseWriteMemory(MemoryOperator):
    """Decoupled Erase-Write Associative Memory (Gated DeltaNet-2 / EDA).

    Separates the erase address k_e and write address k_w from the raw query key k_t:
        M_t = M_{t-1} - beta * (M_{t-1} k_t) k_e^T + eta * v_t k_w^T
    Using an online inverse key Gram sketch P_t = (lambda I + sum k_j k_j^T)^{-1},
    the biorthogonal dual direction k_e = P k_t / (k_t^T P k_t) satisfies:
      - k_e^T k_t = 1  (exact 0.0 overwrite error on unit/repeated keys!)
      - k_e^T k_j ~ 0  (minimal collateral interference on correlated untouched keys!)
    When `learnable_erase=True` (Track 2), learns an explicit erase projection W_E
    and sigmoid-parameterized beta, eta.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        beta: float = 1.0,
        eta: float = 1.0,
        rls_ridge: float = 1e-2,
        normalize_keys: bool = True,
        learnable_erase: bool = False,
        use_bias: bool = False,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        if float(rls_ridge) <= 0.0:
            raise ValueError(f"rls_ridge must be > 0, got {rls_ridge}")
        self.rls_ridge = float(rls_ridge)
        self.normalize_keys = bool(normalize_keys)
        self.learnable_erase = bool(learnable_erase)
        self.use_bias = bool(use_bias)
        self.aug_dim = self.key_dim + (1 if self.use_bias else 0)

        if self.learnable_erase:
            self.erase_proj = nn.Linear(self.aug_dim, self.aug_dim, bias=False)
            with torch.no_grad():
                self.erase_proj.weight.copy_(torch.eye(self.aug_dim))
            self._beta_logit = nn.Parameter(torch.tensor(_inv_sigmoid(float(beta) / 2.0), dtype=torch.float32))
            self._eta_logit = nn.Parameter(torch.tensor(_inv_sigmoid(float(eta) / 2.0), dtype=torch.float32))
            self._fixed_beta = None
            self._fixed_eta = None
        else:
            self.erase_proj = None
            self._beta_logit = None
            self._eta_logit = None
            self._fixed_beta = float(beta)
            self._fixed_eta = float(eta)

    def _get_beta(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor | float:
        if self._beta_logit is not None:
            return 2.0 * torch.sigmoid(self._beta_logit.to(device=device, dtype=dtype))
        return float(self._fixed_beta)

    def _get_eta(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor | float:
        if self._eta_logit is not None:
            return 2.0 * torch.sigmoid(self._eta_logit.to(device=device, dtype=dtype))
        return float(self._fixed_eta)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="decoupled_erase_write",
            family="fast_weights_eda",
            decoupled_kv=True,
            fixed_state_size=True,
            description=(
                "Decoupled Erase-Write memory (EDA / Gated DeltaNet-2) with "
                "Gram-whitened biorthogonal erase and write addresses"
            ),
            has_bias=self.use_bias,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_bias:
            return x
        ones = torch.ones((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
        return torch.cat([x, ones], dim=-1)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        M = torch.zeros((batch_size, self.value_dim, self.aug_dim), device=device, dtype=dtype)
        eye = torch.eye(self.aug_dim, device=device, dtype=dtype)
        P = (eye / self.rls_ridge).unsqueeze(0).expand(batch_size, -1, -1).clone()
        return {"M": M, "P": P}

    def update(
        self,
        state: Dict[str, torch.Tensor],
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        M = state["M"]
        P = state["P"]
        k_aug = self._augment(key)

        beta = self._get_beta(key.device, key.dtype)
        eta = self._get_eta(key.device, key.dtype)

        # Biorthogonal write address k_w = P k_aug / (k_aug^T P k_aug)
        Pk = torch.einsum("bij,bj->bi", P, k_aug)
        h = (k_aug * Pk).sum(dim=-1, keepdim=True)
        k_w = Pk / (h + 1e-6)

        # Decoupled erase address k_e
        if self.erase_proj is not None:
            k_e_in = self.erase_proj(k_aug)
            Pk_e = torch.einsum("bij,bj->bi", P, k_e_in)
            h_e = (k_aug * Pk_e).sum(dim=-1, keepdim=True)
            safe_h_e = torch.where(
                h_e.abs() < 1e-4,
                torch.where(h_e >= 0.0, torch.full_like(h_e, 1e-4), torch.full_like(h_e, -1e-4)),
                h_e,
            )
            k_e = Pk_e / safe_h_e
        else:
            k_e = k_w

        stale = torch.einsum("bva,ba->bv", M, k_aug)
        M_new = M - beta * torch.einsum("bv,ba->bva", stale, k_e) + eta * torch.einsum("bv,ba->bva", value, k_w)

        # Update inverse key Gram sketch P (optionally normalized for scale invariance)
        if self.normalize_keys:
            k_norm = torch.sqrt((k_aug * k_aug).sum(dim=-1, keepdim=True) + 1e-12)
            k_p = k_aug / k_norm
        else:
            k_p = k_aug
        Pk_p = torch.einsum("bij,bj->bi", P, k_p)
        h_p = (k_p * Pk_p).sum(dim=-1, keepdim=True)
        K_p = Pk_p / (1.0 + h_p)
        P_new = P - torch.einsum("bi,bj->bij", K_p, Pk_p)
        P_new = 0.5 * (P_new + P_new.transpose(-1, -2))

        return {"M": M_new, "P": P_new}

    def access(self, state: Dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        return state["M"]

    def readout(self, candidates: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        q_aug = self._augment(query)
        return torch.einsum("bva,ba->bv", candidates, q_aug)

    def integrate(self, readout_vec: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return readout_vec

    def retrieve(self, state: Dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        return self.integrate(self.readout(self.access(state, query), query), query)

    def retrieve_batch(self, state: Dict[str, torch.Tensor], query_keys: torch.Tensor) -> torch.Tensor:
        q_aug = self._augment(query_keys)
        return torch.matmul(q_aug, state["M"].transpose(-1, -2))

    def state_floats(self, state: Dict[str, torch.Tensor], num_writes: int) -> int:
        return self.value_dim * self.aug_dim + self.aug_dim * self.aug_dim

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        d_a = self.aug_dim
        erase_extra = (2 * d_a * d_a) if self.erase_proj is not None else 0
        write_flops = int(num_writes) * (6 * self.value_dim * d_a + 6 * d_a * d_a + erase_extra)
        read_flops = int(num_queries) * (2 * self.value_dim * d_a)
        return write_flops, read_flops


class MultiTimescaleSSMMemory(MemoryOperator):
    """Multi-Timescale Selective State-Space Memory (Survey Sec. 6).

    Maintains S parallel matrix state-space modes with log-spaced decay half-lives
    covering rapid, medium, and long retention horizons:
        H_{t, s} = a_s H_{t-1, s} + b_s * (v_t - a_s H_{t-1, s} k_t) k_t^T / ||k_t||^2
    Combines timescales at query time via energy-aware softmax attention and
    write-gain amplitude calibration.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        num_scales: int = 4,
        min_decay: float = 0.65,
        max_decay: float = 0.995,
        normalize_keys: bool = True,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        if int(num_scales) < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}")
        if not (0.0 < float(min_decay) <= float(max_decay) < 1.0):
            raise ValueError(f"Expected 0 < min_decay <= max_decay < 1, got {min_decay}, {max_decay}")

        self.num_scales = int(num_scales)
        self.min_decay = float(min_decay)
        self.max_decay = float(max_decay)
        self.normalize_keys = bool(normalize_keys)
        self._energy_temp = 6.0

        if self.num_scales == 1:
            decays = torch.tensor([self.max_decay], dtype=torch.float32)
            betas = torch.tensor([1.0], dtype=torch.float32)
        else:
            # Log-spaced continuous decay rates lambda_s = -ln(a_s) -> log-spaced half-lives
            lam_min = -math.log(self.max_decay)
            lam_max = -math.log(self.min_decay)
            lambdas = torch.exp(torch.linspace(math.log(lam_min), math.log(lam_max), self.num_scales))
            decays = torch.exp(-lambdas)  # slow (long half-life) -> fast (short half-life)
            # Slower scales use gentler write gain to preserve early targets against distractors
            betas = torch.linspace(0.5, 1.0, self.num_scales, dtype=torch.float32)

        self.register_buffer("decays", decays)
        self.register_buffer("betas", betas)

    @property
    def half_lives(self) -> torch.Tensor:
        """Return memory half-life tau_s = -ln(2) / ln(a_s) for each timescale."""
        return -math.log(2.0) / torch.log(self.decays.clamp(min=1e-6, max=1.0 - 1e-6))

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="multi_timescale_ssm",
            family="ssm",
            decoupled_kv=True,
            fixed_state_size=True,
            description=(
                f"Multi-timescale selective SSM ({self.num_scales} log-spaced decay scales "
                f"in [{self.min_decay}, {self.max_decay}]) with energy-aware routing"
            ),
            has_bias=False,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.num_scales, self.value_dim, self.key_dim), device=device, dtype=dtype)

    def update(self, state: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        decays = self.decays.to(device=key.device, dtype=key.dtype).view(1, self.num_scales, 1, 1)
        betas = self.betas.to(device=key.device, dtype=key.dtype).view(1, self.num_scales, 1)

        decayed = decays * state
        pred = torch.einsum("bsvk,bk->bsv", decayed, key)
        err = value.unsqueeze(1) - pred

        if self.normalize_keys:
            inv_k2 = 1.0 / ((key * key).sum(dim=-1, keepdim=True) + 1e-6)  # (B, 1)
            step = betas * inv_k2.unsqueeze(1)  # (B, S, 1)
        else:
            step = betas

        return decayed + torch.einsum("bsv,bk->bsvk", err * step, key)

    def access(self, state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Select per-scale candidate readout vectors (B, S, d_v)."""
        return torch.einsum("bsvk,bk->bsv", state, query)

    def readout(self, candidates: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Energy-aware attention across timescales with write-gain calibration."""
        betas = self.betas.to(device=candidates.device, dtype=candidates.dtype).view(1, self.num_scales, 1)
        energies = torch.sqrt((candidates * candidates).sum(dim=-1) + 1e-12)  # (B, S)
        weights = F.softmax(self._energy_temp * energies, dim=-1).unsqueeze(-1)  # (B, S, 1)
        calibrated = candidates / betas
        return (weights * calibrated).sum(dim=1)

    def integrate(self, readout_vec: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return readout_vec

    def retrieve(self, state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return self.integrate(self.readout(self.access(state, query), query), query)

    def retrieve_batch(self, state: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        reads = torch.einsum("bsvk,btk->btsv", state, query_keys)  # (B, T_q, S, d_v)
        betas = self.betas.to(device=query_keys.device, dtype=query_keys.dtype).view(1, 1, self.num_scales, 1)
        energies = torch.sqrt((reads * reads).sum(dim=-1) + 1e-12)  # (B, T_q, S)
        weights = F.softmax(self._energy_temp * energies, dim=-1).unsqueeze(-1)
        calibrated = reads / betas
        return (weights * calibrated).sum(dim=2)

    def state_floats(self, state: torch.Tensor, num_writes: int) -> int:
        return self.num_scales * self.value_dim * self.key_dim

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        kv = self.value_dim * self.key_dim
        write_flops = int(num_writes) * self.num_scales * (5 * kv + self.value_dim)
        read_flops = int(num_queries) * self.num_scales * (2 * kv + 3 * self.value_dim)
        return write_flops, read_flops


class TTTNonlinearEpisodicMemory(MemoryOperator):
    """Level-4 Test-Time Training Nonlinear MLP + Huber-Gated Episodic Memory.

    Structural predictor is a fast-weight 2-layer residual MLP:
        f_phi(x) = W_skip x + b_skip + W_2 gelu(W_1 x + b_1) + b_2
    updated online via explicit manual batched Huber-loss gradient descent over a
    compact rolling replay window (works inside `with torch.no_grad():` AND remains
    out-of-place differentiable!). High-residual exceptions are stored in a bounded
    episodic slot buffer with exact nonlinear drift correction:
        eps_i <- eps_i + (f_old(k_i) - f_new(k_i))
    and cosine-gated retrieval:
        y(q) = f_phi(q) + g(q) * sum_i alpha_i(q) * eps_i.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        hidden_dim: int = 24,
        episodic_slots: int = 8,
        ttt_steps: int = 3,
        ttt_lr: float = 0.08,
        replay_window: int = 16,
        huber_delta: float = 0.4,
        residual_threshold: float = 0.18,
        beta: float = 14.0,
        match_threshold: float = 0.85,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        if int(hidden_dim) < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if int(episodic_slots) < 0:
            raise ValueError(f"episodic_slots must be >= 0, got {episodic_slots}")
        if int(ttt_steps) < 1:
            raise ValueError(f"ttt_steps must be >= 1, got {ttt_steps}")
        if int(replay_window) < 0:
            raise ValueError(f"replay_window must be >= 0, got {replay_window}")

        self.hidden_dim = int(hidden_dim)
        self.episodic_slots = int(episodic_slots)
        self.ttt_steps = int(ttt_steps)
        self.ttt_lr = float(ttt_lr)
        self.replay_window = int(replay_window)
        self.huber_delta = float(huber_delta)
        self.residual_threshold = float(residual_threshold)
        self.beta = float(beta)
        self.match_threshold = float(match_threshold)
        self._wd_skip = 1e-4
        self._wd_nl = 1.5e-2

        # Deterministic template initializations (buffers move seamlessly with .to(device))
        gen = torch.Generator().manual_seed(1337)
        w1_init = torch.randn((1, self.hidden_dim, self.key_dim), generator=gen) * math.sqrt(2.0 / self.key_dim)
        b1_init = (torch.rand((1, self.hidden_dim), generator=gen) - 0.5) * 0.8
        w2_init = torch.randn((1, self.value_dim, self.hidden_dim), generator=gen) * (
            0.05 / math.sqrt(self.hidden_dim)
        )
        self.register_buffer("_w1_init", w1_init)
        self.register_buffer("_b1_init", b1_init)
        self.register_buffer("_w2_init", w2_init)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="ttt_nonlinear_episodic",
            family="ttt_nonlinear",
            decoupled_kv=True,
            fixed_state_size=True,
            description=(
                f"TTT Nonlinear Residual MLP (H={self.hidden_dim}, steps={self.ttt_steps}, "
                f"replay={self.replay_window}) + Huber-Gated Episodic Buffer ({self.episodic_slots} slots)"
            ),
            has_bias=True,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def _mlp_forward_batch(
        self,
        W1: torch.Tensor,
        b1: torch.Tensor,
        W2: torch.Tensor,
        b2: torch.Tensor,
        W_skip: torch.Tensor,
        b_skip: torch.Tensor,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on x: (B, N, d_k) -> (y_hat, U, dU)."""
        Z = torch.einsum("bnk,bhk->bnh", x, W1) + b1.unsqueeze(1)
        U, dU = _gelu_and_grad(Z)
        y_skip = torch.einsum("bnk,bvk->bnv", x, W_skip) + b_skip.unsqueeze(1)
        y_nl = torch.einsum("bnh,bvh->bnv", U, W2) + b2.unsqueeze(1)
        return y_skip + y_nl, U, dU

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, Any]:
        W1 = self._w1_init.to(device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        b1 = self._b1_init.to(device=device, dtype=dtype).expand(batch_size, -1).clone()
        W2 = self._w2_init.to(device=device, dtype=dtype).expand(batch_size, -1, -1).clone()
        b2 = torch.zeros((batch_size, self.value_dim), device=device, dtype=dtype)
        W_skip = torch.zeros((batch_size, self.value_dim, self.key_dim), device=device, dtype=dtype)
        b_skip = torch.zeros((batch_size, self.value_dim), device=device, dtype=dtype)

        buf_k = torch.zeros((batch_size, self.replay_window, self.key_dim), device=device, dtype=dtype)
        buf_v = torch.zeros((batch_size, self.replay_window, self.value_dim), device=device, dtype=dtype)
        buf_valid = torch.zeros((batch_size, self.replay_window), device=device, dtype=torch.bool)

        ep_keys = torch.zeros((batch_size, self.episodic_slots, self.key_dim), device=device, dtype=dtype)
        ep_res = torch.zeros((batch_size, self.episodic_slots, self.value_dim), device=device, dtype=dtype)
        ep_valid = torch.zeros((batch_size, self.episodic_slots), device=device, dtype=torch.bool)

        return {
            "W1": W1,
            "b1": b1,
            "W2": W2,
            "b2": b2,
            "W_skip": W_skip,
            "b_skip": b_skip,
            "buf_k": buf_k,
            "buf_v": buf_v,
            "buf_valid": buf_valid,
            "buf_ptr": 0,
            "ep_keys": ep_keys,
            "ep_res": ep_res,
            "ep_valid": ep_valid,
        }

    def update(self, state: Dict[str, Any], key: torch.Tensor, value: torch.Tensor) -> Dict[str, Any]:
        W1: torch.Tensor = state["W1"]
        b1: torch.Tensor = state["b1"]
        W2: torch.Tensor = state["W2"]
        b2: torch.Tensor = state["b2"]
        W_skip: torch.Tensor = state["W_skip"]
        b_skip: torch.Tensor = state["b_skip"]
        buf_k: torch.Tensor = state["buf_k"]
        buf_v: torch.Tensor = state["buf_v"]
        buf_valid: torch.Tensor = state["buf_valid"]
        buf_ptr: int = int(state["buf_ptr"])
        ep_keys: torch.Tensor = state["ep_keys"]
        ep_res: torch.Tensor = state["ep_res"]
        ep_valid: torch.Tensor = state["ep_valid"]

        device = key.device
        dtype = key.dtype

        # Pre-update predictions on stored episodic keys for exact nonlinear drift correction
        if self.episodic_slots > 0:
            f_old_ep, _, _ = self._mlp_forward_batch(W1, b1, W2, b2, W_skip, b_skip, ep_keys)
        else:
            f_old_ep = None

        # 1. Update rolling replay window (FIFO out-of-place)
        if self.replay_window > 0:
            ptr_t = torch.tensor(buf_ptr, device=device, dtype=torch.long)
            oh = F.one_hot(ptr_t, num_classes=self.replay_window).to(dtype).view(1, self.replay_window, 1)
            buf_k_new = buf_k * (1.0 - oh) + key.unsqueeze(1) * oh
            buf_v_new = buf_v * (1.0 - oh) + value.unsqueeze(1) * oh
            buf_valid_new = buf_valid | (oh.squeeze(-1) > 0.5)
            buf_ptr_new = (buf_ptr + 1) % self.replay_window

            X = buf_k_new
            Y = buf_v_new
            mask = buf_valid_new.to(dtype).unsqueeze(-1)
            n_valid = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            buf_k_new, buf_v_new, buf_valid_new, buf_ptr_new = buf_k, buf_v, buf_valid, 0
            X = key.unsqueeze(1)
            Y = value.unsqueeze(1)
            mask = torch.ones((key.shape[0], 1, 1), device=device, dtype=dtype)
            n_valid = mask

        # 2. Manual batched Huber-loss TTT steps (no autograd.grad dependency; works under torch.no_grad())
        x_scale = ((X * X).sum(dim=-1, keepdim=True) * mask).sum(dim=1, keepdim=True) / n_valid
        inv_x = (1.0 / (x_scale + 0.1)).squeeze(-1)  # (B, 1)
        lr_mat = (self.ttt_lr * 3.5 * inv_x).unsqueeze(-1)  # (B, 1, 1)

        W1_c, b1_c, W2_c, b2_c, W_skip_c, b_skip_c = W1, b1, W2, b2, W_skip, b_skip
        for _ in range(self.ttt_steps):
            Y_hat, U, dU = self._mlp_forward_batch(W1_c, b1_c, W2_c, b2_c, W_skip_c, b_skip_c, X)
            E = (Y_hat - Y) * mask
            r = torch.sqrt((E * E).sum(dim=-1, keepdim=True) + 1e-12)
            w_h = torch.clamp(self.huber_delta / r, max=1.0)
            G_Y = (w_h * E) / n_valid  # (B, N, d_v)

            g_W_skip = torch.einsum("bnv,bnk->bvk", G_Y, X) + self._wd_skip * W_skip_c
            g_b_skip = G_Y.sum(dim=1)
            g_W2 = torch.einsum("bnv,bnh->bvh", G_Y, U) + self._wd_nl * W2_c
            g_b2 = G_Y.sum(dim=1)

            G_U = torch.einsum("bnv,bvh->bnh", G_Y, W2_c)
            G_Z = G_U * dU
            g_W1 = torch.einsum("bnh,bnk->bhk", G_Z, X) + self._wd_nl * W1_c
            g_b1 = G_Z.sum(dim=1)

            W_skip_c = W_skip_c - lr_mat * g_W_skip
            b_skip_c = b_skip_c - (self.ttt_lr * 1.2) * g_b_skip
            W2_c = W2_c - (self.ttt_lr * 2.5) * g_W2
            b2_c = b2_c - (self.ttt_lr * 1.0) * g_b2
            W1_c = W1_c - (lr_mat * 0.8) * g_W1
            b1_c = b1_c - (self.ttt_lr * 1.0) * g_b1

        if self.episodic_slots == 0:
            return {
                "W1": W1_c,
                "b1": b1_c,
                "W2": W2_c,
                "b2": b2_c,
                "W_skip": W_skip_c,
                "b_skip": b_skip_c,
                "buf_k": buf_k_new,
                "buf_v": buf_v_new,
                "buf_valid": buf_valid_new,
                "buf_ptr": buf_ptr_new,
                "ep_keys": ep_keys,
                "ep_res": ep_res,
                "ep_valid": ep_valid,
            }

        # 3. Exact nonlinear drift correction for stored episodic residuals
        f_new_ep, _, _ = self._mlp_forward_batch(W1_c, b1_c, W2_c, b2_c, W_skip_c, b_skip_c, ep_keys)
        assert f_old_ep is not None
        ep_res_adj = ep_res + (f_old_ep - f_new_ep) * ep_valid.unsqueeze(-1).to(dtype)

        prune_thresh = 0.3 * self.residual_threshold
        adj_norms = torch.sqrt((ep_res_adj * ep_res_adj).sum(dim=-1) + 1e-12)
        ep_valid_adj = ep_valid & (adj_norms >= prune_thresh)
        ep_res_adj = ep_res_adj * ep_valid_adj.unsqueeze(-1).to(dtype)

        # 4. Post-update residual for current observation
        f_cur, _, _ = self._mlp_forward_batch(W1_c, b1_c, W2_c, b2_c, W_skip_c, b_skip_c, key.unsqueeze(1))
        eps_post = value - f_cur.squeeze(1)
        post_norm = torch.sqrt((eps_post * eps_post).sum(dim=-1) + 1e-12)

        # 5. Match / insert / evict in episodic slot buffer (out-of-place differentiable)
        key_unit = key / torch.sqrt((key * key).sum(dim=-1, keepdim=True) + 1e-12)
        ep_unit = ep_keys / torch.sqrt((ep_keys * ep_keys).sum(dim=-1, keepdim=True) + 1e-12)
        cos_sim = torch.einsum("bd,bsd->bs", key_unit, ep_unit)
        cos_masked = torch.where(ep_valid_adj, cos_sim, torch.full_like(cos_sim, -2.0))
        max_cos, match_idx = cos_masked.max(dim=-1)
        has_match = max_cos >= self.match_threshold

        empty_mask = ~ep_valid_adj
        has_empty = empty_mask.any(dim=-1)
        empty_idx = empty_mask.to(torch.int64).argmax(dim=-1)

        norms_for_min = torch.where(ep_valid_adj, adj_norms, torch.full_like(adj_norms, float("inf")))
        min_norm, min_idx = norms_for_min.min(dim=-1)

        should_insert = (post_norm > self.residual_threshold) & (has_empty | (post_norm > min_norm))
        target_idx = torch.where(has_match, match_idx, torch.where(has_empty, empty_idx, min_idx))
        should_write = has_match | should_insert

        one_hot = F.one_hot(target_idx, num_classes=self.episodic_slots).to(dtype)
        write_mask_2d = one_hot * should_write.to(dtype).unsqueeze(-1)
        write_mask = write_mask_2d.unsqueeze(-1)

        ep_keys_new = ep_keys * (1.0 - write_mask) + key.unsqueeze(1) * write_mask
        ep_res_new = ep_res_adj * (1.0 - write_mask) + eps_post.unsqueeze(1) * write_mask
        slot_keep_valid = (~has_match) | (post_norm >= prune_thresh)
        ep_valid_new = torch.where(
            write_mask_2d > 0.5,
            slot_keep_valid.unsqueeze(-1).expand_as(ep_valid_adj),
            ep_valid_adj,
        )

        return {
            "W1": W1_c,
            "b1": b1_c,
            "W2": W2_c,
            "b2": b2_c,
            "W_skip": W_skip_c,
            "b_skip": b_skip_c,
            "buf_k": buf_k_new,
            "buf_v": buf_v_new,
            "buf_valid": buf_valid_new,
            "buf_ptr": buf_ptr_new,
            "ep_keys": ep_keys_new,
            "ep_res": ep_res_new,
            "ep_valid": ep_valid_new,
        }

    def access(self, state: Dict[str, Any], query: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Access both structural MLP and cosine-gated episodic residual slots."""
        q_batch = query.unsqueeze(1) if query.ndim == 2 else query
        struct_out, _, _ = self._mlp_forward_batch(
            state["W1"], state["b1"], state["W2"], state["b2"], state["W_skip"], state["b_skip"], q_batch
        )

        if self.episodic_slots == 0:
            zeros = torch.zeros_like(struct_out)
            gate = torch.zeros((*struct_out.shape[:-1], 1), device=struct_out.device, dtype=struct_out.dtype)
            if query.ndim == 2:
                return {"struct_out": struct_out.squeeze(1), "ep_out": zeros.squeeze(1), "gate": gate.squeeze(1)}
            return {"struct_out": struct_out, "ep_out": zeros, "gate": gate}

        ep_keys = state["ep_keys"]
        ep_res = state["ep_res"]
        ep_valid = state["ep_valid"]
        batch_size = q_batch.shape[0]
        dtype = q_batch.dtype

        q_unit = q_batch / torch.sqrt((q_batch * q_batch).sum(dim=-1, keepdim=True) + 1e-12)
        ep_unit = ep_keys / torch.sqrt((ep_keys * ep_keys).sum(dim=-1, keepdim=True) + 1e-12)
        cos_sim = torch.matmul(q_unit, ep_unit.transpose(-1, -2))  # (B, T_q, S)

        valid_exp = ep_valid.unsqueeze(1).expand_as(cos_sim)
        any_valid = ep_valid.any(dim=-1).view(batch_size, 1, 1).to(dtype)

        logits = torch.where(valid_exp, self.beta * cos_sim, torch.full_like(cos_sim, -1e9))
        alpha = F.softmax(logits, dim=-1) * valid_exp.to(dtype)

        cos_for_max = torch.where(valid_exp, cos_sim, torch.full_like(cos_sim, -1.0))
        max_cos = cos_for_max.max(dim=-1, keepdim=True).values
        gate = torch.sigmoid(20.0 * (max_cos - self.match_threshold)) * any_valid
        ep_out = torch.matmul(alpha, ep_res)

        if query.ndim == 2:
            return {"struct_out": struct_out.squeeze(1), "ep_out": ep_out.squeeze(1), "gate": gate.squeeze(1)}
        return {"struct_out": struct_out, "ep_out": ep_out, "gate": gate}

    def readout(self, candidates: Dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        return candidates["struct_out"] + candidates["gate"] * candidates["ep_out"]

    def integrate(self, readout_vec: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return readout_vec

    def retrieve(self, state: Dict[str, Any], query: torch.Tensor) -> torch.Tensor:
        return self.integrate(self.readout(self.access(state, query), query), query)

    def retrieve_batch(self, state: Dict[str, Any], query_keys: torch.Tensor) -> torch.Tensor:
        return self.integrate(self.readout(self.access(state, query_keys), query_keys), query_keys)

    def state_floats(self, state: Dict[str, Any], num_writes: int) -> int:
        # Honest accounting of EVERY persistent float: fast-MLP weights, episodic slots, and replay buffer!
        mlp_floats = (
            self.hidden_dim * self.key_dim
            + self.hidden_dim
            + self.value_dim * self.hidden_dim
            + self.value_dim
            + self.value_dim * self.key_dim
            + self.value_dim
        )
        if state is not None and "ep_valid" in state and self.episodic_slots > 0:
            stored_ep = int(state["ep_valid"].sum(dim=-1).max().item())
        else:
            stored_ep = min(int(num_writes), self.episodic_slots)
        if state is not None and "buf_valid" in state and self.replay_window > 0:
            stored_buf = int(state["buf_valid"].sum(dim=-1).max().item())
        else:
            stored_buf = min(int(num_writes), self.replay_window)
        return mlp_floats + (stored_ep + stored_buf) * (self.key_dim + self.value_dim)

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        h = self.hidden_dim
        dk, dv = self.key_dim, self.value_dim
        r_eff = max(1, min(int(num_writes), self.replay_window)) if self.replay_window > 0 else 1
        mlp_fwd = 2 * (dk * h + h * dv + dk * dv) + 4 * h
        mlp_bwd = 2 * mlp_fwd
        ep_drift = 2 * self.episodic_slots * mlp_fwd + self.episodic_slots * (2 * dk + dv)
        write_flops = int(num_writes) * (self.ttt_steps * r_eff * (mlp_fwd + mlp_bwd) + ep_drift)
        read_flops = int(num_queries) * (mlp_fwd + self.episodic_slots * (2 * dk + 2 * dv + 4))
        return write_flops, read_flops


class SparseMemoryMoE(MemoryOperator):
    """Level-3 Sparse-Write / Sparse-Read Hybrid Memory-MoE.

    Combines three persistent memory substrates:
      1. Bounded Softmax Lookup (`lookup_slots`): sparsely written ONLY on high-surprise
         observations (or updates to existing lookup keys).
      2. Online Ridge Regression (`OnlineRidgeRegressionMemory`, `use_bias=True`): exact
         whitened linear / structural inference with mild Huber protection against outliers.
      3. Multi-Timescale SSM (`MultiTimescaleSSMMemory`, `num_ssm_scales`): rapid adaptation
         for recency and non-stationary rule shifts (M8).

    The Sparse Read Router (`access` -> `readout` -> `integrate`) scores lookup cosine match
    confidence against tracked EMA substrate prediction errors (`err_rls`, `err_ssm`) to
    dynamically dispatch each query to the best substrate(s).
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        lookup_slots: int = 8,
        num_ssm_scales: int = 3,
        rls_ridge: float = 1e-2,
        beta: float = 12.0,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        if int(lookup_slots) < 0:
            raise ValueError(f"lookup_slots must be >= 0, got {lookup_slots}")
        self.lookup_slots = int(lookup_slots)
        self.num_ssm_scales = int(num_ssm_scales)
        self.rls_ridge = float(rls_ridge)
        self.beta = float(beta)
        self.match_threshold = 0.85
        self.surprise_threshold = 0.15
        self._ema_alpha = 0.25

        self.rls = OnlineRidgeRegressionMemory(
            key_dim=key_dim,
            value_dim=value_dim,
            rls_ridge=rls_ridge,
            forgetting_factor=1.0,
            use_bias=True,
            bits_per_float=bits_per_float,
        )
        self.ssm = MultiTimescaleSSMMemory(
            key_dim=key_dim,
            value_dim=value_dim,
            num_scales=num_ssm_scales,
            min_decay=0.65,
            max_decay=0.985,
            normalize_keys=True,
            bits_per_float=bits_per_float,
        )

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="sparse_memory_moe",
            family="sparse_moe",
            decoupled_kv=True,
            fixed_state_size=True,
            description=(
                f"Sparse-Write / Sparse-Read Hybrid Memory-MoE "
                f"(Lookup={self.lookup_slots} slots + Online Ridge + {self.num_ssm_scales}-scale SSM)"
            ),
            has_bias=True,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, Any]:
        return {
            "rls": self.rls.init_state(batch_size, device=device, dtype=dtype),
            "ssm": self.ssm.init_state(batch_size, device=device, dtype=dtype),
            "lk_keys": torch.zeros((batch_size, self.lookup_slots, self.key_dim), device=device, dtype=dtype),
            "lk_vals": torch.zeros((batch_size, self.lookup_slots, self.value_dim), device=device, dtype=dtype),
            "lk_valid": torch.zeros((batch_size, self.lookup_slots), device=device, dtype=torch.bool),
            "err_rls": torch.full((batch_size,), 0.5, device=device, dtype=dtype),
            "err_ssm": torch.full((batch_size,), 0.6, device=device, dtype=dtype),
            "step": 0,
        }

    def update(self, state: Dict[str, Any], key: torch.Tensor, value: torch.Tensor) -> Dict[str, Any]:
        rls_state = state["rls"]
        ssm_state = state["ssm"]
        lk_keys: torch.Tensor = state["lk_keys"]
        lk_vals: torch.Tensor = state["lk_vals"]
        lk_valid: torch.Tensor = state["lk_valid"]
        err_rls: torch.Tensor = state["err_rls"]
        err_ssm: torch.Tensor = state["err_ssm"]
        step: int = int(state["step"])

        dtype = key.dtype

        # 1. Measure pre-update substrate prediction errors (surprise signals)
        pred_rls = self.rls.retrieve(rls_state, key)
        pred_ssm = self.ssm.retrieve(ssm_state, key)
        rls_res = value - pred_rls
        ssm_res = value - pred_ssm
        rls_err_cur = torch.sqrt((rls_res * rls_res).sum(dim=-1) + 1e-12)
        ssm_err_cur = torch.sqrt((ssm_res * ssm_res).sum(dim=-1) + 1e-12)

        # Update EMA substrate accuracy trackers (ignoring early warmup steps for RLS)
        if step >= 2:
            err_rls_new = (1.0 - self._ema_alpha) * err_rls + self._ema_alpha * rls_err_cur
            err_ssm_new = (1.0 - self._ema_alpha) * err_ssm + self._ema_alpha * ssm_err_cur
        else:
            err_rls_new = err_rls
            err_ssm_new = err_ssm

        # 2. Update Online Ridge (with Huber-damped innovation on extreme outliers so exceptions don't corrupt A)
        A = rls_state["A"]
        P = rls_state["P"]
        k_aug = self.rls._augment(key)
        tau = max(3.5 * self.surprise_threshold, 0.5)
        # Only dampen outliers when RLS has been tracking accurately (not during a global rule shift!)
        in_stationary = (err_rls <= err_ssm + 0.15).to(dtype)
        w_huber = torch.clamp(tau / (rls_err_cur + 1e-8), max=1.0)
        w = in_stationary * w_huber + (1.0 - in_stationary) * torch.ones_like(w_huber)
        w_p = w * w
        Pk = torch.einsum("bij,bj->bi", P, k_aug)
        h = (k_aug * Pk).sum(dim=-1)
        K_a = (w / (1.0 + h)).unsqueeze(-1) * Pk
        K_p = (w_p / (1.0 + w_p * h)).unsqueeze(-1) * Pk
        A_new = A + torch.einsum("bv,ba->bva", rls_res, K_a)
        P_new = P - torch.einsum("bi,bj->bij", K_p, Pk)
        P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
        rls_new = {"A": A_new, "P": P_new}

        # 3. Update Multi-Timescale SSM
        ssm_new = self.ssm.update(ssm_state, key, value)

        # 4. Sparse Write Router for Bounded Softmax Lookup
        if self.lookup_slots == 0:
            return {
                "rls": rls_new,
                "ssm": ssm_new,
                "lk_keys": lk_keys,
                "lk_vals": lk_vals,
                "lk_valid": lk_valid,
                "err_rls": err_rls_new,
                "err_ssm": err_ssm_new,
                "step": step + 1,
            }

        # Re-evaluate post-update RLS surprise for current point AND stored lookup points
        post_pred = self.rls.retrieve(rls_new, key)
        post_err = torch.sqrt(((value - post_pred) ** 2).sum(dim=-1) + 1e-12)

        lk_pred = self.rls.retrieve_batch(rls_new, lk_keys)
        lk_surprise = torch.sqrt(((lk_vals - lk_pred) ** 2).sum(dim=-1) + 1e-12)
        prune_thresh = 0.3 * self.surprise_threshold
        lk_valid_adj = lk_valid & (lk_surprise >= prune_thresh)

        key_unit = key / torch.sqrt((key * key).sum(dim=-1, keepdim=True) + 1e-12)
        lk_unit = lk_keys / torch.sqrt((lk_keys * lk_keys).sum(dim=-1, keepdim=True) + 1e-12)
        cos_sim = torch.einsum("bd,bsd->bs", key_unit, lk_unit)
        cos_masked = torch.where(lk_valid_adj, cos_sim, torch.full_like(cos_sim, -2.0))
        max_cos, match_idx = cos_masked.max(dim=-1)
        has_match = max_cos >= self.match_threshold

        empty_mask = ~lk_valid_adj
        has_empty = empty_mask.any(dim=-1)
        empty_idx = empty_mask.to(torch.int64).argmax(dim=-1)

        surp_for_min = torch.where(lk_valid_adj, lk_surprise, torch.full_like(lk_surprise, float("inf")))
        min_surp, min_idx = surp_for_min.min(dim=-1)

        should_insert = (post_err > self.surprise_threshold) & (has_empty | (post_err > min_surp))
        target_idx = torch.where(has_match, match_idx, torch.where(has_empty, empty_idx, min_idx))
        should_write = has_match | should_insert

        one_hot = F.one_hot(target_idx, num_classes=self.lookup_slots).to(dtype)
        write_mask_2d = one_hot * should_write.to(dtype).unsqueeze(-1)
        write_mask = write_mask_2d.unsqueeze(-1)

        lk_keys_new = lk_keys * (1.0 - write_mask) + key.unsqueeze(1) * write_mask
        lk_vals_new = lk_vals * (1.0 - write_mask) + value.unsqueeze(1) * write_mask
        slot_keep_valid = (~has_match) | (post_err >= prune_thresh)
        lk_valid_new = torch.where(
            write_mask_2d > 0.5,
            slot_keep_valid.unsqueeze(-1).expand_as(lk_valid_adj),
            lk_valid_adj,
        )

        return {
            "rls": rls_new,
            "ssm": ssm_new,
            "lk_keys": lk_keys_new,
            "lk_vals": lk_vals_new,
            "lk_valid": lk_valid_new,
            "err_rls": err_rls_new,
            "err_ssm": err_ssm_new,
            "step": step + 1,
        }

    def access(self, state: Dict[str, Any], query: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Sparse Read Router: query all three substrates and compute routing confidence scores."""
        is_single = query.ndim == 2
        q_batch = query.unsqueeze(1) if is_single else query
        batch_size = q_batch.shape[0]
        dtype = q_batch.dtype

        v_rls = self.rls.retrieve_batch(state["rls"], q_batch)  # (B, T_q, d_v)
        v_ssm = self.ssm.retrieve_batch(state["ssm"], q_batch)  # (B, T_q, d_v)

        # Router preference between RLS (stationary structural/whitened) and SSM (fast recency / rule shift)
        err_diff = (state["err_ssm"] - state["err_rls"]).view(batch_size, 1, 1)
        w_rls = torch.sigmoid(8.0 * err_diff)

        if self.lookup_slots > 0:
            lk_keys = state["lk_keys"]
            lk_vals = state["lk_vals"]
            lk_valid = state["lk_valid"]

            q_unit = q_batch / torch.sqrt((q_batch * q_batch).sum(dim=-1, keepdim=True) + 1e-12)
            lk_unit = lk_keys / torch.sqrt((lk_keys * lk_keys).sum(dim=-1, keepdim=True) + 1e-12)
            cos_sim = torch.matmul(q_unit, lk_unit.transpose(-1, -2))  # (B, T_q, S)

            valid_exp = lk_valid.unsqueeze(1).expand_as(cos_sim)
            any_valid = lk_valid.any(dim=-1).view(batch_size, 1, 1).to(dtype)

            logits = torch.where(valid_exp, self.beta * cos_sim, torch.full_like(cos_sim, -1e9))
            alpha = F.softmax(logits, dim=-1) * valid_exp.to(dtype)
            v_lookup = torch.matmul(alpha, lk_vals)

            cos_for_max = torch.where(valid_exp, cos_sim, torch.full_like(cos_sim, -1.0))
            max_cos = cos_for_max.max(dim=-1, keepdim=True).values
            g_lookup = torch.sigmoid(20.0 * (max_cos - self.match_threshold)) * any_valid
        else:
            v_lookup = torch.zeros_like(v_rls)
            g_lookup = torch.zeros((*v_rls.shape[:-1], 1), device=q_batch.device, dtype=dtype)

        if is_single:
            return {
                "v_rls": v_rls.squeeze(1),
                "v_ssm": v_ssm.squeeze(1),
                "v_lookup": v_lookup.squeeze(1),
                "w_rls": w_rls.squeeze(1),
                "g_lookup": g_lookup.squeeze(1),
            }
        return {
            "v_rls": v_rls,
            "v_ssm": v_ssm,
            "v_lookup": v_lookup,
            "w_rls": w_rls,
            "g_lookup": g_lookup,
        }

    def readout(self, candidates: Dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        v_param = candidates["w_rls"] * candidates["v_rls"] + (1.0 - candidates["w_rls"]) * candidates["v_ssm"]
        return candidates["g_lookup"] * candidates["v_lookup"] + (1.0 - candidates["g_lookup"]) * v_param

    def integrate(self, readout_vec: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        return readout_vec

    def retrieve(self, state: Dict[str, Any], query: torch.Tensor) -> torch.Tensor:
        return self.integrate(self.readout(self.access(state, query), query), query)

    def retrieve_batch(self, state: Dict[str, Any], query_keys: torch.Tensor) -> torch.Tensor:
        return self.integrate(self.readout(self.access(state, query_keys), query_keys), query_keys)

    def state_floats(self, state: Dict[str, Any], num_writes: int) -> int:
        rls_f = self.rls.state_floats(state["rls"] if state is not None else None, num_writes)
        ssm_f = self.ssm.state_floats(state["ssm"] if state is not None else None, num_writes)
        if state is not None and "lk_valid" in state and self.lookup_slots > 0:
            stored_lk = int(state["lk_valid"].sum(dim=-1).max().item())
        else:
            stored_lk = min(int(num_writes), self.lookup_slots)
        lk_f = stored_lk * (self.key_dim + self.value_dim)
        # +2 floats for persistent EMA router error trackers (err_rls, err_ssm)
        return rls_f + ssm_f + lk_f + 2

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        rls_w, rls_r = self.rls.estimate_flops(num_writes, num_queries)
        ssm_w, ssm_r = self.ssm.estimate_flops(num_writes, num_queries)
        lk_w = int(num_writes) * self.lookup_slots * (2 * self.value_dim * self.rls.aug_dim + 2 * self.key_dim)
        lk_r = int(num_queries) * self.lookup_slots * (2 * self.key_dim + 2 * self.value_dim + 4)
        return rls_w + ssm_w + lk_w, rls_r + ssm_r + lk_r
