"""MemoryGym differentiable memory operators and Phase 02 theory checks."""

from __future__ import annotations

from typing import Any

from memory_gym.core import MemoryOperator
from memory_gym.operators.attention import SoftmaxAttentionMemory, TiedKVAttentionMemory
from memory_gym.operators.end_to_end import EndToEndMemoryModel, build_matched_e2e_model
from memory_gym.operators.fast_weights import (
    DeltaRuleMemory,
    GatedDeltaRuleMemory,
    LinearAttentionMemory,
)
from memory_gym.operators.phase05 import (
    DecoupledEraseWriteMemory,
    MultiTimescaleSSMMemory,
    OnlineRidgeRegressionMemory,
    SparseMemoryMoE,
    TTTNonlinearEpisodicMemory,
)
from memory_gym.operators.structural_episodic import StructuralEpisodicMemory
from memory_gym.operators.theory_checks import run_all_theory_checks


def build_operator(name: str, key_dim: int, value_dim: int, **kwargs: Any) -> MemoryOperator:
    """Instantiate a MemoryOperator by canonical registry name."""
    key = name.strip().lower()
    if key == "softmax_attention":
        return SoftmaxAttentionMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "softmax_bounded":
        max_slots = kwargs.pop("max_slots", 16)
        return SoftmaxAttentionMemory(key_dim=key_dim, value_dim=value_dim, max_slots=max_slots, **kwargs)
    if key == "tied_kv_attention":
        return TiedKVAttentionMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "linear_attention":
        return LinearAttentionMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "delta_rule":
        return DeltaRuleMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "gated_delta_rule":
        return GatedDeltaRuleMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "structural_episodic":
        mode = kwargs.pop("structural_mode", "rls")
        return StructuralEpisodicMemory(key_dim=key_dim, value_dim=value_dim, structural_mode=mode, **kwargs)
    if key == "structural_episodic_delta":
        kwargs.pop("structural_mode", None)
        return StructuralEpisodicMemory(key_dim=key_dim, value_dim=value_dim, structural_mode="delta", **kwargs)
    if key == "online_ridge_regression":
        return OnlineRidgeRegressionMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "online_ridge_forgetting":
        forgetting_factor = kwargs.pop("forgetting_factor", 0.90)
        return OnlineRidgeRegressionMemory(
            key_dim=key_dim,
            value_dim=value_dim,
            forgetting_factor=forgetting_factor,
            **kwargs,
        )
    if key == "decoupled_erase_write":
        return DecoupledEraseWriteMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "multi_timescale_ssm":
        return MultiTimescaleSSMMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "ttt_nonlinear_episodic":
        return TTTNonlinearEpisodicMemory(key_dim=key_dim, value_dim=value_dim, **kwargs)
    if key == "sparse_memory_moe":
        return SparseMemoryMoE(key_dim=key_dim, value_dim=value_dim, **kwargs)
    raise ValueError(
        f"Unknown memory operator {name!r}. Supported: "
        "'softmax_attention', 'softmax_bounded', 'tied_kv_attention', "
        "'linear_attention', 'delta_rule', 'gated_delta_rule', "
        "'structural_episodic', 'structural_episodic_delta', "
        "'online_ridge_regression', 'online_ridge_forgetting', "
        "'decoupled_erase_write', 'multi_timescale_ssm', "
        "'ttt_nonlinear_episodic', 'sparse_memory_moe'."
    )


__all__ = [
    "SoftmaxAttentionMemory",
    "TiedKVAttentionMemory",
    "LinearAttentionMemory",
    "DeltaRuleMemory",
    "GatedDeltaRuleMemory",
    "StructuralEpisodicMemory",
    "OnlineRidgeRegressionMemory",
    "DecoupledEraseWriteMemory",
    "MultiTimescaleSSMMemory",
    "TTTNonlinearEpisodicMemory",
    "SparseMemoryMoE",
    "EndToEndMemoryModel",
    "build_matched_e2e_model",
    "run_all_theory_checks",
    "build_operator",
]
