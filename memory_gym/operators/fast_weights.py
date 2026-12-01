"""Fast-Weight Matrix Memory Operators: Linear Attention, Delta Rule, and Gated Delta Rule."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from memory_gym.core import MemoryOperator, OperatorSpec


def _inv_sigmoid(p: float) -> float:
    clamped = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(clamped / (1.0 - clamped))


def _augment_ones(x: torch.Tensor, use_bias: bool) -> torch.Tensor:
    if not use_bias:
        return x
    ones = torch.ones((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
    return torch.cat([x, ones], dim=-1)


class LinearAttentionMemory(MemoryOperator):
    """Additive outer-product fast-weight memory (Linear Attention / Hebbian).

    Update:   M_t = M_{t-1} + eta * v_t k_tilde_t^T
    Retrieve: y(q) = M q_tilde
    where k_tilde = [k; 1] when use_bias=True, else k.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        eta: float = 1.0,
        normalize_keys: bool = False,
        use_bias: bool = False,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        self.eta = float(eta)
        self.normalize_keys = bool(normalize_keys)
        self.use_bias = bool(use_bias)
        self.aug_dim = self.key_dim + (1 if self.use_bias else 0)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="linear_attention_bias" if self.use_bias else "linear_attention",
            family="fast_weights",
            decoupled_kv=True,
            fixed_state_size=True,
            description="Additive outer-product linear attention memory M_t = M_{t-1} + eta v_t k_t^T",
            has_bias=self.use_bias,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def _prep_write_key(self, key: torch.Tensor) -> torch.Tensor:
        if self.normalize_keys:
            key = key / (key.norm(dim=-1, keepdim=True) + 1e-8)
        return _augment_ones(key, self.use_bias)

    def _prep_query(self, query: torch.Tensor) -> torch.Tensor:
        return _augment_ones(query, self.use_bias)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.value_dim, self.aug_dim), device=device, dtype=dtype)

    def update(self, state: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        k_aug = self._prep_write_key(key)
        return state + self.eta * torch.einsum("bv,bk->bvk", value, k_aug)

    def write_sequence(
        self,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        k_aug = self._prep_write_key(write_keys)
        delta_m = self.eta * torch.matmul(write_values.transpose(-1, -2), k_aug)
        if state is None:
            return delta_m
        return state + delta_m

    def retrieve(self, state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        q_aug = self._prep_query(query)
        return torch.einsum("bvk,bk->bv", state, q_aug)

    def retrieve_batch(self, state: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        q_aug = self._prep_query(query_keys)
        return torch.matmul(q_aug, state.transpose(-1, -2))

    def state_floats(self, state: torch.Tensor, num_writes: int) -> int:
        return self.value_dim * self.aug_dim

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        kv = self.value_dim * self.aug_dim
        norm_cost = 3 * self.key_dim if self.normalize_keys else 0
        write_flops = int(num_writes) * (2 * kv + norm_cost)
        read_flops = int(num_queries) * (2 * kv)
        return write_flops, read_flops


class DeltaRuleMemory(MemoryOperator):
    """Error-correcting fast-weight Delta Rule memory (Widrow-Hoff / Unbiased NLMS).

    When normalize_keys=True, uses the unbiased NLMS step so M is mathematically
    consistent with retrieve(q) = M q on BOTH unit and non-unit keys:
        pred  = M_{t-1} k_tilde_t
        step  = eta / (||k_tilde_t||_2^2 + 1e-6)
        M_t   = M_{t-1} + step * (v_t - pred) k_tilde_t^T
    When normalize_keys=False:
        M_t   = M_{t-1} + eta * (v_t - M_{t-1} k_tilde_t) k_tilde_t^T
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        eta: float = 1.0,
        normalize_keys: bool = True,
        learnable_eta: bool = False,
        use_bias: bool = False,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        self.normalize_keys = bool(normalize_keys)
        self.learnable_eta = bool(learnable_eta)
        self.use_bias = bool(use_bias)
        self.aug_dim = self.key_dim + (1 if self.use_bias else 0)
        if self.learnable_eta:
            # Parameterize eta in (0, 2) via 2 * sigmoid(logit), exact 1.0 at logit = 0.0
            self._eta_logit = nn.Parameter(torch.tensor(_inv_sigmoid(float(eta) / 2.0), dtype=torch.float32))
            self._fixed_eta = None
        else:
            self._eta_logit = None
            self._fixed_eta = float(eta)

    def get_eta(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor | float:
        if self._eta_logit is not None:
            return 2.0 * torch.sigmoid(self._eta_logit.to(device=device, dtype=dtype))
        return float(self._fixed_eta)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="delta_rule_bias" if self.use_bias else "delta_rule",
            family="fast_weights",
            decoupled_kv=True,
            fixed_state_size=True,
            description=(
                "Error-correcting unbiased NLMS delta rule memory "
                "M_t = M_{t-1} + (eta / (||k||^2 + eps)) (v_t - M_{t-1} k) k^T"
            ),
            has_bias=self.use_bias,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.value_dim, self.aug_dim), device=device, dtype=dtype)

    def update(self, state: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        k_aug = _augment_ones(key, self.use_bias)
        pred = torch.einsum("bvk,bk->bv", state, k_aug)
        error = value - pred
        eta = self.get_eta(dtype=key.dtype, device=key.device)
        if self.normalize_keys:
            denom = (k_aug * k_aug).sum(dim=-1, keepdim=True).clamp(min=1e-6)
            step = eta / denom
            return state + torch.einsum("bv,bk->bvk", error * step, k_aug)
        return state + eta * torch.einsum("bv,bk->bvk", error, k_aug)

    def retrieve(self, state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        q_aug = _augment_ones(query, self.use_bias)
        return torch.einsum("bvk,bk->bv", state, q_aug)

    def retrieve_batch(self, state: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        q_aug = _augment_ones(query_keys, self.use_bias)
        return torch.matmul(q_aug, state.transpose(-1, -2))

    def state_floats(self, state: torch.Tensor, num_writes: int) -> int:
        return self.value_dim * self.aug_dim

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        kv = self.value_dim * self.aug_dim
        norm_cost = 2 * self.aug_dim if self.normalize_keys else 0
        write_flops = int(num_writes) * (4 * kv + self.value_dim + norm_cost)
        read_flops = int(num_queries) * (2 * kv)
        return write_flops, read_flops


class GatedDeltaRuleMemory(MemoryOperator):
    """Selective-forgetting Gated Delta Rule memory (Gated DeltaNet / Unbiased NLMS).

    Update (normalize_keys=True):
        decayed = gamma * M_{t-1}
        pred    = decayed @ k_tilde_t
        step    = eta / (||k_tilde_t||_2^2 + 1e-6)
        M_t     = decayed + step * (v_t - pred) k_tilde_t^T
    Retrieve:
        y(q) = M q_tilde
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        decay: float = 0.95,
        eta: float = 1.0,
        normalize_keys: bool = True,
        learnable: bool = True,
        use_bias: bool = False,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        self.normalize_keys = bool(normalize_keys)
        self.learnable = bool(learnable)
        self.use_bias = bool(use_bias)
        self.aug_dim = self.key_dim + (1 if self.use_bias else 0)
        if self.learnable:
            self._decay_logit = nn.Parameter(torch.tensor(_inv_sigmoid(float(decay)), dtype=torch.float32))
            self._eta_logit = nn.Parameter(torch.tensor(_inv_sigmoid(float(eta) / 2.0), dtype=torch.float32))
            self._fixed_decay = None
            self._fixed_eta = None
        else:
            self._decay_logit = None
            self._eta_logit = None
            self._fixed_decay = float(decay)
            self._fixed_eta = float(eta)

    def get_decay(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor | float:
        if self._decay_logit is not None:
            return torch.sigmoid(self._decay_logit.to(device=device, dtype=dtype))
        return float(self._fixed_decay)

    def get_eta(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor | float:
        if self._eta_logit is not None:
            return 2.0 * torch.sigmoid(self._eta_logit.to(device=device, dtype=dtype))
        return float(self._fixed_eta)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name="gated_delta_rule_bias" if self.use_bias else "gated_delta_rule",
            family="fast_weights",
            decoupled_kv=True,
            fixed_state_size=True,
            description="Gated unbiased NLMS delta rule memory with selective decay gamma and step eta",
            has_bias=self.use_bias,
            access_complexity="O(1)",
            supports_multihop=True,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros((batch_size, self.value_dim, self.aug_dim), device=device, dtype=dtype)

    def update(self, state: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        k_aug = _augment_ones(key, self.use_bias)
        gamma = self.get_decay(dtype=key.dtype, device=key.device)
        eta = self.get_eta(dtype=key.dtype, device=key.device)
        decayed = gamma * state
        pred = torch.einsum("bvk,bk->bv", decayed, k_aug)
        error = value - pred
        if self.normalize_keys:
            denom = (k_aug * k_aug).sum(dim=-1, keepdim=True).clamp(min=1e-6)
            step = eta / denom
            return decayed + torch.einsum("bv,bk->bvk", error * step, k_aug)
        return decayed + eta * torch.einsum("bv,bk->bvk", error, k_aug)

    def retrieve(self, state: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        q_aug = _augment_ones(query, self.use_bias)
        return torch.einsum("bvk,bk->bv", state, q_aug)

    def retrieve_batch(self, state: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        q_aug = _augment_ones(query_keys, self.use_bias)
        return torch.matmul(q_aug, state.transpose(-1, -2))

    def state_floats(self, state: torch.Tensor, num_writes: int) -> int:
        return self.value_dim * self.aug_dim

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        kv = self.value_dim * self.aug_dim
        norm_cost = 2 * self.aug_dim if self.normalize_keys else 0
        write_flops = int(num_writes) * (5 * kv + self.value_dim + norm_cost)
        read_flops = int(num_queries) * (2 * kv)
        return write_flops, read_flops
