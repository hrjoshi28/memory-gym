"""Core interfaces and data contracts for MemoryGym.

Implements both the compact 3-operator streaming view (E, U, R) and the
5-operation unified memory taxonomy (Representation, Update, Access, Readout,
Integration) from Tan et al. (2026):

    M_t = U(M_{t-1}, (k_t, v_t))
    C_t = A(q_t, M_t)
    r_t = R(q_t, C_t)
    o_t = I(r_t, q_t)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class OperatorSpec:
    """Metadata describing a memory operator's mathematical structure."""

    name: str
    family: str
    decoupled_kv: bool
    fixed_state_size: bool
    description: str
    has_bias: bool = False
    access_complexity: str = "O(1)"
    supports_multihop: bool = True


@dataclass
class MemoryCost:
    """Exact accounting of memory state footprint and compute FLOPs."""

    state_floats: int
    bits_per_float: int = 32
    write_flops: int = 0
    read_flops: int = 0

    @property
    def state_bits(self) -> int:
        return self.state_floats * self.bits_per_float

    @property
    def state_bytes(self) -> float:
        return self.state_bits / 8.0

    @property
    def total_flops(self) -> int:
        return self.write_flops + self.read_flops


@dataclass
class TaskMetadata:
    """Information-theoretic and structural metadata for a procedural episode."""

    task_id: str  # e.g. "M1_associative", "M4_latent_world", "M8_rule_shift"
    ability: str  # M1..M8
    num_writes: int
    num_queries: int
    key_dim: int
    value_dim: int
    source_entropy_bits: float  # Analytical exact H(V|K) for discrete, or finite-precision budget
    is_discrete: bool = False
    num_classes: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Episode:
    """A single procedural memory episode with write stream and query evaluation set.

    Shapes:
        write_keys:   (B, T_w, d_k) float tensor
        write_values: (B, T_w, d_v) float tensor
        query_keys:   (B, T_q, d_k) float tensor
        query_targets:(B, T_q, d_v) float tensor
        query_labels: optional (B, T_q) long tensor for discrete class targets
        query_masks:  optional dict of boolean masks (B, T_q) for sub-metrics
        raw_write_tokens: optional (B, T_w, d_in) for Track 2 learned encoders
        raw_query_tokens: optional (B, T_q, d_in) for Track 2 learned encoders
    """

    write_keys: torch.Tensor
    write_values: torch.Tensor
    query_keys: torch.Tensor
    query_targets: torch.Tensor
    metadata: TaskMetadata
    query_labels: Optional[torch.Tensor] = None
    query_masks: Dict[str, torch.Tensor] = field(default_factory=dict)
    raw_write_tokens: Optional[torch.Tensor] = None
    raw_query_tokens: Optional[torch.Tensor] = None

    @property
    def batch_size(self) -> int:
        return int(self.write_keys.shape[0])

    @property
    def num_writes(self) -> int:
        return int(self.write_keys.shape[1])

    @property
    def num_queries(self) -> int:
        return int(self.query_keys.shape[1])

    def to(self, device: torch.device | str) -> "Episode":
        return Episode(
            write_keys=self.write_keys.to(device),
            write_values=self.write_values.to(device),
            query_keys=self.query_keys.to(device),
            query_targets=self.query_targets.to(device),
            metadata=self.metadata,
            query_labels=None if self.query_labels is None else self.query_labels.to(device),
            query_masks={k: v.to(device) for k, v in self.query_masks.items()},
            raw_write_tokens=None if self.raw_write_tokens is None else self.raw_write_tokens.to(device),
            raw_query_tokens=None if self.raw_query_tokens is None else self.raw_query_tokens.to(device),
        )


@dataclass
class EvaluationRecord:
    """Structured record of one experiment run / sweep point."""

    phase: str
    experiment: str
    track: str  # "track1_ideal_kv" or "track2_learned_e2e"
    operator: str
    task_id: str
    seed: int
    params: Dict[str, Any]
    metrics: Dict[str, float]
    cost: Dict[str, float]


class MemoryOperator(nn.Module, ABC):
    """Universal differentiable streaming memory operator.

    Supports the 5-operation memory taxonomy:
        1. Representation: state = init_state(batch_size, device, dtype)
        2. Update:         state = update(state, key, value)
        3. Access:         candidates = access(state, query)
        4. Readout:        read = readout(candidates, query)
        5. Integration:    out = integrate(read, query)

    For backward compatibility, subclasses implementing `retrieve(state, query)`
    automatically participate in `access` -> `readout` -> `integrate`, while
    hybrid/sparse architectures can override `access`, `readout`, and `integrate`
    directly.
    """

    def __init__(self, key_dim: int, value_dim: int, bits_per_float: int = 32) -> None:
        super().__init__()
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.bits_per_float = int(bits_per_float)

    @property
    @abstractmethod
    def spec(self) -> OperatorSpec:
        """Return static metadata about this memory operator."""

    @abstractmethod
    def init_state(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Any:
        """Create an empty initial memory state M_0."""

    @abstractmethod
    def update(self, state: Any, key: torch.Tensor, value: torch.Tensor) -> Any:
        """Update memory state with one step: key (B, d_k), value (B, d_v) -> new state."""

    def access(self, state: Any, query: torch.Tensor) -> Any:
        """Access operator A(q_t, M_t): select eligible memory candidates/substrates."""
        return state

    def readout(self, candidates: Any, query: torch.Tensor) -> torch.Tensor:
        """Readout operator R(q_t, C_t): decode eligible memory into a vector."""
        return self.retrieve(candidates, query)

    def integrate(self, readout_vec: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Integration operator I(r_t, q_t): combine readout signals into output o_t."""
        return readout_vec

    @abstractmethod
    def retrieve(self, state: Any, query: torch.Tensor) -> torch.Tensor:
        """Retrieve from memory state given query (B, d_k) -> (B, d_v)."""

    @abstractmethod
    def state_floats(self, state: Any, num_writes: int) -> int:
        """Number of scalar floats stored per batch item in the memory state."""

    @abstractmethod
    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        """Return (write_flops, read_flops) per batch item for an episode."""

    def write_sequence(
        self,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        state: Any = None,
    ) -> Any:
        """Stream a sequence of (key, value) pairs of shape (B, T, d_k), (B, T, d_v)."""
        batch_size, num_writes, _ = write_keys.shape
        if state is None:
            state = self.init_state(batch_size, device=write_keys.device, dtype=write_keys.dtype)
        for t in range(num_writes):
            state = self.update(state, write_keys[:, t, :], write_values[:, t, :])
        return state

    def retrieve_batch(self, state: Any, query_keys: torch.Tensor) -> torch.Tensor:
        """Retrieve for a batch of queries of shape (B, T_q, d_k) -> (B, T_q, d_v)."""
        num_queries = query_keys.shape[1]
        outputs: List[torch.Tensor] = []
        for t in range(num_queries):
            q_t = query_keys[:, t, :]
            candidates = self.access(state, q_t)
            read = self.readout(candidates, q_t)
            outputs.append(self.integrate(read, q_t))
        return torch.stack(outputs, dim=1)

    def retrieve_multihop(
        self,
        state: Any,
        query_keys: torch.Tensor,
        hops: int = 2,
        normalize_intermediate: bool = True,
    ) -> torch.Tensor:
        """Iterative multi-hop retrieval: q^(h+1) = R(M, q^(h)) for relational composition (M6).

        Requires key_dim == value_dim for hops > 1.
        """
        if hops < 1:
            raise ValueError(f"hops must be >= 1, got {hops}")
        if hops > 1 and self.key_dim != self.value_dim:
            raise ValueError(
                f"Multi-hop retrieval requires key_dim == value_dim, got {self.key_dim} vs {self.value_dim}"
            )
        cur = query_keys
        for h in range(hops):
            cur = self.retrieve_batch(state, cur)
            if normalize_intermediate and h < hops - 1:
                cur = cur / torch.linalg.vector_norm(cur, dim=-1, keepdim=True).clamp(min=1e-8)
        return cur

    def run_episode(
        self,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        query_keys: torch.Tensor,
        hops: int = 1,
    ) -> Tuple[torch.Tensor, Any, MemoryCost]:
        """Execute full write-then-query episode and return (predictions, state, cost)."""
        num_writes = int(write_keys.shape[1])
        num_queries = int(query_keys.shape[1])
        state = self.write_sequence(write_keys, write_values)
        if hops == 1:
            predictions = self.retrieve_batch(state, query_keys)
        else:
            predictions = self.retrieve_multihop(state, query_keys, hops=hops)
        w_flops, r_flops = self.estimate_flops(num_writes, num_queries * hops)
        cost = MemoryCost(
            state_floats=self.state_floats(state, num_writes),
            bits_per_float=self.bits_per_float,
            write_flops=w_flops,
            read_flops=r_flops,
        )
        return predictions, state, cost
