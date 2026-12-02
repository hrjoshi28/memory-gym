"""Paired order and rule-return controls for the M8 latent-rule task."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from memory_gym.tasks.generators import _make_generator


@dataclass(frozen=True)
class RuleRecords:
    keys: torch.Tensor
    values: torch.Tensor

    def to(self, device: torch.device | str) -> RuleRecords:
        return RuleRecords(self.keys.to(device), self.values.to(device))


@dataclass(frozen=True)
class TemporalRevision:
    """Evaluator-only grouping of raw writes and common independent probes."""

    first_a: RuleRecords
    first_c: RuleRecords
    middle_b: RuleRecords
    return_a: RuleRecords
    query_keys: torch.Tensor
    query_a: torch.Tensor
    query_b: torch.Tensor

    def to(self, device: torch.device | str) -> TemporalRevision:
        return TemporalRevision(
            self.first_a.to(device),
            self.first_c.to(device),
            self.middle_b.to(device),
            self.return_a.to(device),
            self.query_keys.to(device),
            self.query_a.to(device),
            self.query_b.to(device),
        )


def generate_temporal_revision(
    seed: int,
    batch_size: int,
    *,
    phase_writes: int,
    num_queries: int = 48,
    key_dim: int = 4,
) -> TemporalRevision:
    """Draw A, B and C as exchangeable orthogonal unit-norm linear rules.

    AB and BA use identical A/B records in swapped block order. ABA and
    CBA replace only the initial rule on the same first-block keys and
    share the later B and independent return-A records exactly. All paths
    use the same fresh query keys. Keys are standard Gaussian, so each
    rule has unit population target variance and squared pairwise gap 2.
    """
    if min(batch_size, phase_writes, num_queries) < 1 or key_dim < 3:
        raise ValueError("Use positive batch, phase and query counts and key_dim >= 3.")

    gen = _make_generator(seed)
    draws = torch.randn((batch_size, key_dim, 3), generator=gen, dtype=torch.float32)
    directions, triangular = torch.linalg.qr(draws)
    sign = torch.sign(torch.diagonal(triangular, dim1=-2, dim2=-1))
    rules = (directions * torch.where(sign >= 0, 1.0, -1.0).unsqueeze(-2)).unbind(-1)

    shape = (batch_size, phase_writes, key_dim)
    first_keys = torch.randn(shape, generator=gen, dtype=torch.float32)
    keys_b = torch.randn(shape, generator=gen, dtype=torch.float32)
    return_keys = torch.randn(shape, generator=gen, dtype=torch.float32)
    probes = torch.randn((batch_size, num_queries, key_dim), generator=gen, dtype=torch.float32)

    a, b, c = (rule.unsqueeze(-1) for rule in rules)
    return TemporalRevision(
        first_a=RuleRecords(first_keys, first_keys @ a),
        first_c=RuleRecords(first_keys, first_keys @ c),
        middle_b=RuleRecords(keys_b, keys_b @ b),
        return_a=RuleRecords(return_keys, return_keys @ a),
        query_keys=probes,
        query_a=probes @ a,
        query_b=probes @ b,
    )
