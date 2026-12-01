"""Decoupled and Tied-KV Attention Memory Operators."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from memory_gym.core import MemoryOperator, OperatorSpec


class SoftmaxAttentionMemory(MemoryOperator):
    """Decoupled KV-cache softmax associative memory.

    Stores (key, value) pairs in a FIFO buffer (unbounded or capped at `max_slots`)
    and retrieves via scaled dot-product softmax attention:
        y(q) = sum_j softmax_j(beta * q^T k_j) v_j
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        beta: Optional[float] = None,
        max_slots: Optional[int] = None,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        if max_slots is not None and int(max_slots) < 1:
            raise ValueError(f"max_slots must be >= 1 or None, got {max_slots}")
        self.beta = float(beta) if beta is not None else float(key_dim) ** -0.5
        self.max_slots = int(max_slots) if max_slots is not None else None

    @property
    def spec(self) -> OperatorSpec:
        name = "softmax_attention" if self.max_slots is None else f"softmax_attention_s{self.max_slots}"
        return OperatorSpec(
            name=name,
            family="attention",
            decoupled_kv=True,
            fixed_state_size=self.max_slots is not None,
            description=(
                "Decoupled KV-cache softmax attention"
                + ("" if self.max_slots is None else f" with FIFO cap of {self.max_slots} slots")
            ),
            has_bias=False,
            access_complexity="O(T)" if self.max_slots is None else "O(S)",
            supports_multihop=True,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        return {
            "keys": torch.empty((batch_size, 0, self.key_dim), device=device, dtype=dtype),
            "values": torch.empty((batch_size, 0, self.value_dim), device=device, dtype=dtype),
        }

    def update(
        self,
        state: Dict[str, torch.Tensor],
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        keys = torch.cat([state["keys"], key.unsqueeze(1)], dim=1)
        values = torch.cat([state["values"], value.unsqueeze(1)], dim=1)
        if self.max_slots is not None and keys.shape[1] > self.max_slots:
            keys = keys[:, -self.max_slots :, :]
            values = values[:, -self.max_slots :, :]
        return {"keys": keys, "values": values}

    def write_sequence(
        self,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        if state is None:
            keys = write_keys
            values = write_values
        else:
            keys = torch.cat([state["keys"], write_keys], dim=1)
            values = torch.cat([state["values"], write_values], dim=1)
        if self.max_slots is not None and keys.shape[1] > self.max_slots:
            keys = keys[:, -self.max_slots :, :]
            values = values[:, -self.max_slots :, :]
        return {"keys": keys, "values": values}

    def retrieve(self, state: Dict[str, torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        keys = state["keys"]
        values = state["values"]
        if keys.shape[1] == 0:
            return torch.zeros((query.shape[0], self.value_dim), device=query.device, dtype=query.dtype)
        scores = self.beta * torch.einsum("bd,btd->bt", query, keys)
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("bt,btv->bv", weights, values)

    def retrieve_batch(self, state: Dict[str, torch.Tensor], query_keys: torch.Tensor) -> torch.Tensor:
        keys = state["keys"]
        values = state["values"]
        if keys.shape[1] == 0:
            return torch.zeros(
                (query_keys.shape[0], query_keys.shape[1], self.value_dim),
                device=query_keys.device,
                dtype=query_keys.dtype,
            )
        scores = self.beta * torch.matmul(query_keys, keys.transpose(-1, -2))
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, values)

    def state_floats(self, state: Dict[str, torch.Tensor], num_writes: int) -> int:
        if state is not None and "keys" in state:
            stored = int(state["keys"].shape[1])
        else:
            stored = min(num_writes, self.max_slots) if self.max_slots is not None else int(num_writes)
        return stored * (self.key_dim + self.value_dim)

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        stored = min(num_writes, self.max_slots) if self.max_slots is not None else int(num_writes)
        write_flops = int(num_writes) * (self.key_dim + self.value_dim)
        read_flops = int(num_queries) * stored * (2 * self.key_dim + 2 * self.value_dim + 4)
        return write_flops, read_flops


class TiedKVAttentionMemory(MemoryOperator):
    """Auto-associative tied K=V attention memory (Architecture A).

    Enforces key_dim == value_dim and stores `value` as BOTH key and value
    (ignoring the separate key address), faithfully testing Architecture A:
      - mode="softmax": s_j = q^T v_j, y(q) = sum_j softmax_j(beta * q^T v_j) v_j
      - mode="linear":  M = sum_j v_j v_j^T (symmetric PSD), y(q) = M q
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: Optional[int] = None,
        beta: Optional[float] = None,
        mode: str = "softmax",
        max_slots: Optional[int] = None,
        bits_per_float: int = 32,
    ) -> None:
        resolved_value_dim = int(key_dim) if value_dim is None else int(value_dim)
        if resolved_value_dim != int(key_dim):
            raise ValueError(
                f"TiedKVAttentionMemory requires key_dim == value_dim, got {key_dim} vs {resolved_value_dim}"
            )
        if mode not in ("softmax", "linear"):
            raise ValueError(f"TiedKVAttentionMemory mode must be 'softmax' or 'linear', got {mode!r}")
        if max_slots is not None and int(max_slots) < 1:
            raise ValueError(f"max_slots must be >= 1 or None, got {max_slots}")
        super().__init__(key_dim=key_dim, value_dim=resolved_value_dim, bits_per_float=bits_per_float)
        self.beta = float(beta) if beta is not None else float(key_dim) ** -0.5
        self.mode = mode
        self.max_slots = int(max_slots) if max_slots is not None else None

    @property
    def spec(self) -> OperatorSpec:
        name = "tied_kv_attention" if self.mode == "softmax" else f"tied_kv_attention_{self.mode}"
        access_cx = "O(1)" if self.mode == "linear" else ("O(T)" if self.max_slots is None else "O(S)")
        return OperatorSpec(
            name=name,
            family="attention_tied",
            decoupled_kv=False,
            fixed_state_size=(self.mode == "linear") or (self.max_slots is not None),
            description=f"Auto-associative tied K=V memory ({self.mode} mode)",
            has_bias=False,
            access_complexity=access_cx,
            supports_multihop=True,
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Any:
        if self.mode == "linear":
            return torch.zeros((batch_size, self.key_dim, self.key_dim), device=device, dtype=dtype)
        return {"values": torch.empty((batch_size, 0, self.key_dim), device=device, dtype=dtype)}

    def update(self, state: Any, key: torch.Tensor, value: torch.Tensor) -> Any:
        # Tied K=V intentionally ignores `key` and stores `value` as both key and value.
        if self.mode == "linear":
            return state + torch.einsum("bi,bj->bij", value, value)
        values = torch.cat([state["values"], value.unsqueeze(1)], dim=1)
        if self.max_slots is not None and values.shape[1] > self.max_slots:
            values = values[:, -self.max_slots :, :]
        return {"values": values}

    def write_sequence(
        self,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        state: Any = None,
    ) -> Any:
        if self.mode == "linear":
            delta_m = torch.matmul(write_values.transpose(-1, -2), write_values)
            if state is None:
                return delta_m
            return state + delta_m
        if state is None:
            values = write_values
        else:
            values = torch.cat([state["values"], write_values], dim=1)
        if self.max_slots is not None and values.shape[1] > self.max_slots:
            values = values[:, -self.max_slots :, :]
        return {"values": values}

    def retrieve(self, state: Any, query: torch.Tensor) -> torch.Tensor:
        if self.mode == "linear":
            return torch.einsum("bij,bj->bi", state, query)
        values = state["values"]
        if values.shape[1] == 0:
            return torch.zeros((query.shape[0], self.value_dim), device=query.device, dtype=query.dtype)
        scores = self.beta * torch.einsum("bd,btd->bt", query, values)
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("bt,btd->bd", weights, values)

    def retrieve_batch(self, state: Any, query_keys: torch.Tensor) -> torch.Tensor:
        if self.mode == "linear":
            return torch.matmul(query_keys, state.transpose(-1, -2))
        values = state["values"]
        if values.shape[1] == 0:
            return torch.zeros(
                (query_keys.shape[0], query_keys.shape[1], self.value_dim),
                device=query_keys.device,
                dtype=query_keys.dtype,
            )
        scores = self.beta * torch.matmul(query_keys, values.transpose(-1, -2))
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, values)

    def state_floats(self, state: Any, num_writes: int) -> int:
        if self.mode == "linear":
            return self.key_dim * self.key_dim
        if state is not None and isinstance(state, dict) and "values" in state:
            stored = int(state["values"].shape[1])
        else:
            stored = min(num_writes, self.max_slots) if self.max_slots is not None else int(num_writes)
        return stored * self.key_dim

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        if self.mode == "linear":
            d2 = self.key_dim * self.key_dim
            return int(num_writes) * (2 * d2), int(num_queries) * (2 * d2)
        stored = min(num_writes, self.max_slots) if self.max_slots is not None else int(num_writes)
        write_flops = int(num_writes) * self.key_dim
        read_flops = int(num_queries) * stored * (4 * self.key_dim + 4)
        return write_flops, read_flops
