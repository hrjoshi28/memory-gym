"""Commit one rule family and preserve selected raw observations in bounded state."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from memory_gym.tasks.mixed_rule_stream import candidate_features


@dataclass
class CompiledState:
    family: torch.Tensor
    rule: torch.Tensor
    inverse_covariance: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor

    def bytes_per_history(self) -> int:
        return sum(t.untyped_storage().nbytes() for t in vars(self).values()) // len(self.family)


def _project(x, family):
    features = candidate_features(x)
    index = family.long().reshape(-1, 1, 1, 1).expand(-1, x.shape[1], 1, x.shape[-1])
    return features.gather(-2, index).squeeze(-2)


def _predict(features, rule):
    return (features * rule[:, None]).sum(-1, keepdim=True)


def exact_hit_read(keys, values, query, default):
    """Answer raw-key hits exactly, otherwise use the inferred rule."""
    match = (keys[:, None] == query[:, :, None]).all(-1)
    index = match.to(torch.int32).argmax(-1)
    stored = values.gather(1, index[:, :, None].expand(-1, -1, values.shape[-1]))
    return torch.where(match.any(-1, keepdim=True), stored, default)


def write_compiled(write_x, write_y, family, prefix_weights, prefix, *,
                   slots=8, ridge=0.03, threshold=0.35) -> CompiledState:
    """Use the prefix to initialize the selected model and then stream one rule.

    Readers access raw retained keys. Rule changes can change which retained raw
    records have the largest residual magnitude. The full prefix is discardable
    once the initial state is formed. Slot scores are computed when needed.
    """
    # The route is a one-byte persistent field from the first post-prefix write.
    family = family.to(torch.uint8).contiguous()
    initial_keys = write_x[:, :prefix]
    initial_values = write_y[:, :prefix]
    features = _project(initial_keys, family)
    rows = torch.arange(len(family), device=family.device)
    rule = prefix_weights[rows, family.long()].contiguous()
    residual = (initial_values - _predict(features, rule)).abs()
    weight = (threshold / residual.clamp_min(1e-7)).clamp(max=1.0)
    eye = torch.eye(write_x.shape[-1], device=write_x.device, dtype=write_x.dtype)
    precision = features.mT @ (weight * features) + prefix * ridge * eye
    inverse_covariance = torch.linalg.solve(precision, eye.expand_as(precision))
    indices = residual.squeeze(-1).topk(slots, sorted=False).indices
    keys = initial_keys.gather(1, indices[:, :, None].expand(-1, -1, write_x.shape[-1]))
    values = initial_values.gather(1, indices[:, :, None])

    for t in range(prefix, write_x.shape[1]):
        key, value = write_x[:, t], write_y[:, t]
        feature = _project(key[:, None], family).squeeze(1)
        error = value.squeeze(-1) - (feature * rule).sum(-1)
        robust_weight = (threshold / error.abs().clamp_min(1e-7)).clamp(max=1.0)
        direction = (inverse_covariance @ feature[:, :, None]).squeeze(-1)
        gain = robust_weight / (1.0 + robust_weight * (feature * direction).sum(-1))
        rule = rule + (gain * error)[:, None] * direction
        inverse_covariance = inverse_covariance - gain[:, None, None] * (
            direction[:, :, None] * direction[:, None, :]
        )

        slot_scores = (values - _predict(_project(keys, family), rule)).abs().squeeze(-1)
        low, index = slot_scores.min(dim=-1)
        score = (value.squeeze(-1) - (feature * rule).sum(-1)).abs()
        replace = torch.arange(slots, device=key.device)[None] == index[:, None]
        replace = replace & (score > low)[:, None]
        keys = torch.where(replace[:, :, None], key[:, None], keys)
        values = torch.where(replace[:, :, None], value[:, None], values)

    return CompiledState(family, rule, inverse_covariance, keys, values)


def read_compiled(state: CompiledState, query: torch.Tensor) -> torch.Tensor:
    default = _predict(_project(query, state.family), state.rule)
    return exact_hit_read(state.keys, state.values, query, default)
