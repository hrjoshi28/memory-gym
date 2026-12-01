"""Track 2 End-to-End Learned Memory Wrapper Model.

Wraps any MemoryOperator with matched-capacity learnable encoders (E_K, E_V, E_Q)
and readout decoder head (R_dec), separating memory-machinery limits from
learned-representation effects under controlled active parameter counts and compute.

For tied-KV operators (`not memory_operator.spec.decoupled_kv`), no unused
`key_encoder` is instantiated, so every registered parameter receives gradient.
Use `build_matched_e2e_model(...)` to automatically size `hidden_dim` so active
gradient-receiving parameter budgets are genuinely matched across decoupled and
tied-KV architectures.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from memory_gym.core import Episode, MemoryCost, MemoryOperator


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


def _mlp_param_count(in_dim: int, hidden_dim: int, out_dim: int) -> int:
    # Linear(in, h) + LayerNorm(h) + Linear(h, out)
    return hidden_dim * (in_dim + out_dim + 3) + out_dim


class EndToEndMemoryModel(nn.Module):
    """Differentiable Track 2 model wrapping any MemoryOperator.

    Components:
        E_K (decoupled only): input_dim -> memory_operator.key_dim
        E_V:                  input_dim -> memory_operator.value_dim
        E_Q:                  input_dim -> memory_operator.key_dim
        R_dec:                memory_operator.value_dim -> (num_classes or output_dim)

    Supports both concatenated raw token inputs (`raw_write_tokens` / `raw_query_tokens`
    or `[write_keys, write_values]` when `input_dim == d_k + d_v`) and separate key/value
    streams (when `input_dim == d_k == d_v`).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        memory_operator: MemoryOperator,
        hidden_dim: int = 32,
        num_classes: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes) if num_classes is not None else None
        self.memory = memory_operator

        mem_k_dim = self.memory.key_dim
        mem_v_dim = self.memory.value_dim
        self.decoupled_kv = bool(self.memory.spec.decoupled_kv)
        if not self.decoupled_kv and mem_k_dim != mem_v_dim:
            raise ValueError(
                f"Tied-KV operator requires key_dim == value_dim, got {mem_k_dim} vs {mem_v_dim}"
            )

        if self.decoupled_kv:
            self.key_encoder: Optional[nn.Module] = _make_mlp(self.input_dim, self.hidden_dim, mem_k_dim)
        else:
            # Tied K=V ignores separate key address; omit key_encoder to avoid dead parameters
            self.key_encoder = None

        self.value_encoder = _make_mlp(self.input_dim, self.hidden_dim, mem_v_dim)
        self.query_encoder = _make_mlp(self.input_dim, self.hidden_dim, mem_k_dim)

        final_out_dim = self.num_classes if self.num_classes is not None else self.output_dim
        self.readout = _make_mlp(mem_v_dim, self.hidden_dim, final_out_dim)

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_active_parameters(self) -> int:
        """Return number of trainable parameters that participate in the forward/backward graph."""
        active_modules = [self.value_encoder, self.query_encoder, self.readout, self.memory]
        if self.key_encoder is not None:
            active_modules.append(self.key_encoder)
        seen = set()
        total = 0
        for mod in active_modules:
            for p in mod.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
        return total

    def _fit_dim(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        if d == self.input_dim:
            return x
        if d < self.input_dim:
            return F.pad(x, (0, self.input_dim - d), mode="constant", value=0.0)
        return x[..., : self.input_dim]

    def _extract_inputs(self, episode: Episode) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract (write_k_in, write_v_in, query_in) matching self.input_dim."""
        d_k = episode.write_keys.shape[-1]
        d_v = episode.write_values.shape[-1]

        if episode.raw_write_tokens is not None and episode.raw_write_tokens.shape[-1] == self.input_dim:
            write_k_in = episode.raw_write_tokens
            write_v_in = episode.raw_write_tokens
        elif d_k + d_v == self.input_dim:
            joint = torch.cat([episode.write_keys, episode.write_values], dim=-1)
            write_k_in = joint
            write_v_in = joint
        elif d_k == self.input_dim and d_v == self.input_dim:
            write_k_in = episode.write_keys
            write_v_in = episode.write_values
        else:
            write_k_in = self._fit_dim(episode.write_keys)
            write_v_in = self._fit_dim(episode.write_values)

        if episode.raw_query_tokens is not None and episode.raw_query_tokens.shape[-1] == self.input_dim:
            query_in = episode.raw_query_tokens
        else:
            query_in = self._fit_dim(episode.query_keys)

        return write_k_in, write_v_in, query_in

    def forward(self, episode: Episode) -> Tuple[torch.Tensor, MemoryCost]:
        """Run full encode -> memory write/retrieve -> decode pass on an Episode."""
        write_k_in, write_v_in, query_in = self._extract_inputs(episode)

        v_enc = self.value_encoder(write_v_in)
        k_enc = v_enc if self.key_encoder is None else self.key_encoder(write_k_in)
        q_enc = self.query_encoder(query_in)

        retrieved, _, cost = self.memory.run_episode(k_enc, v_enc, q_enc)
        predictions = self.readout(retrieved)
        return predictions, cost


def build_matched_e2e_model(
    input_dim: int,
    output_dim: int,
    memory_operator: MemoryOperator,
    target_active_params: Optional[int] = None,
    base_hidden_dim: int = 32,
    num_classes: Optional[int] = None,
) -> EndToEndMemoryModel:
    """Build an EndToEndMemoryModel whose active gradient-receiving parameter count
    matches `target_active_params` (default: decoupled model at `base_hidden_dim`).

    For tied-KV operators (3 MLPs instead of 4), automatically widens `hidden_dim`
    so active parameters match decoupled baselines within ~2% (often exact) with
    zero dead parameters.
    """
    in_d = int(input_dim)
    out_d = int(output_dim)
    base_h = int(base_hidden_dim)
    final_out = int(num_classes) if num_classes is not None else out_d
    mem_k = memory_operator.key_dim
    mem_v = memory_operator.value_dim
    op_params = sum(p.numel() for p in memory_operator.parameters() if p.requires_grad)

    if target_active_params is None:
        target = (
            _mlp_param_count(in_d, base_h, mem_k)
            + _mlp_param_count(in_d, base_h, mem_v)
            + _mlp_param_count(in_d, base_h, mem_k)
            + _mlp_param_count(mem_v, base_h, final_out)
        )
    else:
        target = int(target_active_params)

    decoupled = bool(memory_operator.spec.decoupled_kv)
    if decoupled and target_active_params is None and op_params == 0:
        chosen_h = base_h
    else:
        if decoupled:
            slope = (in_d + mem_k + 3) + (in_d + mem_v + 3) + (in_d + mem_k + 3) + (mem_v + final_out + 3)
            intercept = 2 * mem_k + mem_v + final_out + op_params
        else:
            slope = (in_d + mem_v + 3) + (in_d + mem_k + 3) + (mem_v + final_out + 3)
            intercept = mem_v + mem_k + final_out + op_params

        approx_h = max(4, int(round((target - intercept) / max(slope, 1))))
        candidates = [max(4, approx_h + d) for d in (-2, -1, 0, 1, 2)]
        chosen_h = min(candidates, key=lambda h: abs(h * slope + intercept - target))

    return EndToEndMemoryModel(
        input_dim=in_d,
        output_dim=out_d,
        memory_operator=memory_operator,
        hidden_dim=chosen_h,
        num_classes=num_classes,
    )
