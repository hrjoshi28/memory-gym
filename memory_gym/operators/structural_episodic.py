"""Structural + Episodic Decomposed Memory Operator (Phase 04 Hypothesis).

Decomposes memory into a compact structural predictor plus a bounded residual
episodic slot buffer:
    M = M_structural + M_episodic
    eps_t = v_t - f_struct(k_t)
    y(q)  = f_struct(q) + g(q) * sum_i alpha_i(q) * eps_i

where f_struct(k) = W k + b is learned online via robust Huber-damped RLS
(structural_mode="rls") or robust normalized delta rule (structural_mode="delta"),
and g(q) = sigmoid(20 * (max_i cos(q, k_i) - match_threshold)) gates episodic
residual recall so unseen OOD queries receive pure structural generalization.

Supports explicit ablation switches (`use_huber`, `use_drift_correction`,
`use_retrieval_gate`) and the 5-op `(Representation, Update, Access, Readout,
Integration)` interface.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from memory_gym.core import MemoryOperator, OperatorSpec


class StructuralEpisodicMemory(MemoryOperator):
    """Hybrid Structural + Episodic Residual Memory Operator."""

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        episodic_slots: int = 8,
        structural_mode: str = "rls",
        structural_lr: float = 0.5,
        rls_ridge: float = 1e-2,
        residual_threshold: float = 0.15,
        beta: float = 14.0,
        match_threshold: float = 0.85,
        use_bias: bool = True,
        use_huber: bool = True,
        use_drift_correction: bool = True,
        use_retrieval_gate: bool = True,
        bits_per_float: int = 32,
    ) -> None:
        super().__init__(key_dim=key_dim, value_dim=value_dim, bits_per_float=bits_per_float)
        if structural_mode not in ("rls", "delta"):
            raise ValueError(f"structural_mode must be 'rls' or 'delta', got {structural_mode!r}")
        if int(episodic_slots) < 0:
            raise ValueError(f"episodic_slots must be >= 0, got {episodic_slots}")
        if float(rls_ridge) <= 0.0:
            raise ValueError(f"rls_ridge must be > 0, got {rls_ridge}")

        self.episodic_slots = int(episodic_slots)
        self.structural_mode = structural_mode
        self.structural_lr = float(structural_lr)
        self.rls_ridge = float(rls_ridge)
        self.residual_threshold = float(residual_threshold)
        self.beta = float(beta)
        self.match_threshold = float(match_threshold)
        self.use_bias = bool(use_bias)
        self.use_huber = bool(use_huber)
        self.use_drift_correction = bool(use_drift_correction)
        self.use_retrieval_gate = bool(use_retrieval_gate)
        self.aug_dim = self.key_dim + (1 if self.use_bias else 0)
        self._rls_forgetting = 0.95

    @property
    def spec(self) -> OperatorSpec:
        name = "structural_episodic" if self.structural_mode == "rls" else "structural_episodic_delta"
        return OperatorSpec(
            name=name,
            family="structural_episodic",
            decoupled_kv=True,
            fixed_state_size=True,
            description=(
                f"Decomposed Structural ({self.structural_mode.upper()}) + "
                f"Episodic Residual Buffer ({self.episodic_slots} slots)"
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
    ) -> Dict[str, Any]:
        A = torch.zeros((batch_size, self.value_dim, self.aug_dim), device=device, dtype=dtype)
        P: Optional[torch.Tensor]
        if self.structural_mode == "rls":
            eye = torch.eye(self.aug_dim, device=device, dtype=dtype)
            P = (eye / self.rls_ridge).unsqueeze(0).expand(batch_size, -1, -1).clone()
        else:
            P = None

        ep_keys = torch.zeros((batch_size, self.episodic_slots, self.key_dim), device=device, dtype=dtype)
        ep_res = torch.zeros((batch_size, self.episodic_slots, self.value_dim), device=device, dtype=dtype)
        ep_valid = torch.zeros((batch_size, self.episodic_slots), device=device, dtype=torch.bool)
        return {
            "A": A,
            "P": P,
            "ep_keys": ep_keys,
            "ep_res": ep_res,
            "ep_valid": ep_valid,
        }

    def update(self, state: Dict[str, Any], key: torch.Tensor, value: torch.Tensor) -> Dict[str, Any]:
        A: torch.Tensor = state["A"]
        P: Optional[torch.Tensor] = state["P"]
        ep_keys: torch.Tensor = state["ep_keys"]
        ep_res: torch.Tensor = state["ep_res"]
        ep_valid: torch.Tensor = state["ep_valid"]

        batch_size = key.shape[0]
        dtype = key.dtype
        k_tilde = self._augment(key)

        # 1. Structural prediction & residual
        pred = torch.einsum("bva,ba->bv", A, k_tilde)
        eps = value - pred
        res_norm = torch.sqrt((eps * eps).sum(dim=-1) + 1e-12)

        # 2. Robust Huber M-estimator gating (or un-gated weight=1 when ablated)
        if self.use_huber:
            tau = max(3.5 * self.residual_threshold, 1e-3)
            w = torch.clamp(tau / (res_norm + 1e-8), max=1.0)
        else:
            w = torch.ones_like(res_norm)

        if self.structural_mode == "rls":
            assert P is not None
            w_p = w * w
            g_eff = (1.0 - (1.0 - self._rls_forgetting) * w_p).view(batch_size, 1, 1)
            P_scaled = P / g_eff
            Pk = torch.einsum("bai,bi->ba", P_scaled, k_tilde)
            h = (k_tilde * Pk).sum(dim=-1)
            K_a = (w / (1.0 + h)).unsqueeze(-1) * Pk
            K_p = (w_p / (1.0 + w_p * h)).unsqueeze(-1) * Pk
            delta_A = torch.einsum("bv,ba->bva", eps, K_a)
            P_new = P_scaled - torch.einsum("ba,bi->bai", K_p, Pk)
            P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
        else:
            k_norm2 = (k_tilde * k_tilde).sum(dim=-1) + self.rls_ridge
            step = (self.structural_lr * w / k_norm2).unsqueeze(-1)
            delta_A = torch.einsum("bv,ba->bva", eps * step, k_tilde)
            P_new = None

        A_new = A + delta_A

        if self.episodic_slots == 0:
            return {
                "A": A_new,
                "P": P_new,
                "ep_keys": ep_keys,
                "ep_res": ep_res,
                "ep_valid": ep_valid,
            }

        # 3. Optional drift-correction of stored episodic residuals (A_new k_i + eps_i = v_i)
        prune_thresh = 0.3 * self.residual_threshold
        if self.use_drift_correction:
            ep_k_tilde = self._augment(ep_keys)
            drift = torch.einsum("bva,bsa->bsv", delta_A, ep_k_tilde)
            ep_res_adj = ep_res - drift * ep_valid.unsqueeze(-1).to(dtype)
            adj_norms = torch.sqrt((ep_res_adj * ep_res_adj).sum(dim=-1) + 1e-12)
            ep_valid_adj = ep_valid & (adj_norms >= prune_thresh)
            ep_res_adj = ep_res_adj * ep_valid_adj.unsqueeze(-1).to(dtype)
        else:
            ep_res_adj = ep_res
            adj_norms = torch.sqrt((ep_res_adj * ep_res_adj).sum(dim=-1) + 1e-12)
            ep_valid_adj = ep_valid

        # 4. Compute post-update residual for current observation
        eps_post = value - torch.einsum("bva,ba->bv", A_new, k_tilde)
        post_norm = torch.sqrt((eps_post * eps_post).sum(dim=-1) + 1e-12)

        # 5. Match against existing slots (for overwriting edited/repeated keys)
        key_unit = key / torch.sqrt((key * key).sum(dim=-1, keepdim=True) + 1e-12)
        ep_unit = ep_keys / torch.sqrt((ep_keys * ep_keys).sum(dim=-1, keepdim=True) + 1e-12)
        cos_sim = torch.einsum("bd,bsd->bs", key_unit, ep_unit)
        cos_masked = torch.where(ep_valid_adj, cos_sim, torch.full_like(cos_sim, -2.0))
        max_cos, match_idx = cos_masked.max(dim=-1)
        has_match = max_cos >= self.match_threshold

        # 6. Otherwise insert into an empty slot or evict the smallest-residual slot
        empty_mask = ~ep_valid_adj
        has_empty = empty_mask.any(dim=-1)
        empty_idx = empty_mask.to(torch.int64).argmax(dim=-1)

        norms_for_min = torch.where(ep_valid_adj, adj_norms, torch.full_like(adj_norms, float("inf")))
        min_norm, min_idx = norms_for_min.min(dim=-1)

        should_insert = (post_norm > self.residual_threshold) & (has_empty | (post_norm > min_norm))
        target_idx = torch.where(has_match, match_idx, torch.where(has_empty, empty_idx, min_idx))
        should_write = has_match | should_insert

        # Out-of-place differentiable slot update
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
            "A": A_new,
            "P": P_new,
            "ep_keys": ep_keys_new,
            "ep_res": ep_res_new,
            "ep_valid": ep_valid_new,
        }

    def access(self, state: Dict[str, Any], query: torch.Tensor) -> Dict[str, Any]:
        """Access operator A(q, M): select structural weights and compute episodic match weights & gate.

        Accepts either single-step queries (B, d_k) or batched queries (B, T_q, d_k).
        """
        squeeze = query.dim() == 2
        q_3d = query.unsqueeze(1) if squeeze else query

        ep_keys: torch.Tensor = state["ep_keys"]
        ep_res: torch.Tensor = state["ep_res"]
        ep_valid: torch.Tensor = state["ep_valid"]

        if self.episodic_slots == 0:
            return {
                "A": state["A"],
                "ep_res": ep_res,
                "alpha": None,
                "gate": None,
                "squeeze": squeeze,
            }

        batch_size = q_3d.shape[0]
        dtype = q_3d.dtype

        q_unit = q_3d / torch.sqrt((q_3d * q_3d).sum(dim=-1, keepdim=True) + 1e-12)
        ep_unit = ep_keys / torch.sqrt((ep_keys * ep_keys).sum(dim=-1, keepdim=True) + 1e-12)
        cos_sim = torch.matmul(q_unit, ep_unit.transpose(-1, -2))  # (B, T_q, S)

        valid_exp = ep_valid.unsqueeze(1).expand_as(cos_sim)
        any_valid = ep_valid.any(dim=-1).view(batch_size, 1, 1).to(dtype)

        logits = torch.where(valid_exp, self.beta * cos_sim, torch.full_like(cos_sim, -1e9))
        alpha = F.softmax(logits, dim=-1) * valid_exp.to(dtype)

        if self.use_retrieval_gate:
            cos_for_max = torch.where(valid_exp, cos_sim, torch.full_like(cos_sim, -1.0))
            max_cos = cos_for_max.max(dim=-1, keepdim=True).values
            gate = torch.sigmoid(20.0 * (max_cos - self.match_threshold)) * any_valid
        else:
            gate = any_valid.expand(batch_size, q_3d.shape[1], 1)

        return {
            "A": state["A"],
            "ep_res": ep_res,
            "alpha": alpha,
            "gate": gate,
            "squeeze": squeeze,
        }

    def readout(self, candidates: Dict[str, Any], query: torch.Tensor) -> torch.Tensor:
        """Readout operator R(q, C): decode structural prediction plus gated episodic residual."""
        squeeze = candidates["squeeze"]
        q_3d = query.unsqueeze(1) if squeeze else query
        q_tilde = self._augment(q_3d)
        struct_out = torch.matmul(q_tilde, candidates["A"].transpose(-1, -2))

        if candidates["alpha"] is None:
            out = struct_out
        else:
            ep_out = torch.matmul(candidates["alpha"], candidates["ep_res"])
            out = struct_out + candidates["gate"] * ep_out

        return out.squeeze(1) if squeeze else out

    def integrate(self, readout_vec: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Integration operator I(r, q): return integrated memory output."""
        return readout_vec

    def retrieve_batch(self, state: Dict[str, Any], query_keys: torch.Tensor) -> torch.Tensor:
        candidates = self.access(state, query_keys)
        read = self.readout(candidates, query_keys)
        return self.integrate(read, query_keys)

    def retrieve(self, state: Dict[str, Any], query: torch.Tensor) -> torch.Tensor:
        candidates = self.access(state, query)
        read = self.readout(candidates, query)
        return self.integrate(read, query)

    def state_floats(self, state: Dict[str, Any], num_writes: int) -> int:
        # Honest accounting of EVERY persistent float: W, optional b, optional P, and stored (k, eps) slots.
        w_floats = self.value_dim * self.key_dim
        b_floats = self.value_dim if self.use_bias else 0
        p_floats = (self.aug_dim * self.aug_dim) if self.structural_mode == "rls" else 0
        if state is not None and "ep_valid" in state and self.episodic_slots > 0:
            stored_slots = int(state["ep_valid"].sum(dim=-1).max().item())
        else:
            stored_slots = min(int(num_writes), self.episodic_slots)
        ep_floats = stored_slots * (self.key_dim + self.value_dim)
        return w_floats + b_floats + p_floats + ep_floats

    def estimate_flops(self, num_writes: int, num_queries: int) -> Tuple[int, int]:
        d_a = self.aug_dim
        s = self.episodic_slots
        if self.structural_mode == "rls":
            struct_w = 4 * self.value_dim * d_a + 4 * d_a * d_a + d_a
        else:
            struct_w = 4 * self.value_dim * d_a + 3 * d_a
        ep_w = s * (2 * self.value_dim * d_a + 2 * self.key_dim + self.value_dim)
        write_flops = int(num_writes) * (struct_w + ep_w)
        read_flops = int(num_queries) * (
            2 * self.value_dim * d_a + s * (2 * self.key_dim + 2 * self.value_dim + 4)
        )
        return write_flops, read_flops
