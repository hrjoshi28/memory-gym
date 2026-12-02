"""Generate unlabelled streams from a library of equally sized rule families."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from memory_gym.tasks.generators import _make_generator, _normalize

INPUT_DIM = 4
FAMILY_NAMES = ("linear", "interaction", "periodic")
NOISE_STD = 0.05
EXCEPTION_MAGNITUDE = 3.0


@dataclass(frozen=True)
class MixedRuleStream:
    """The writer receives write_x and write_y. Latent variables and masks are for scoring."""

    write_x: torch.Tensor
    write_y: torch.Tensor
    is_exception: torch.Tensor
    query_x: torch.Tensor
    query_y: torch.Tensor
    family: torch.Tensor
    theta: torch.Tensor

    def to(self, device: torch.device | str) -> MixedRuleStream:
        return MixedRuleStream(
            write_x=self.write_x.to(device),
            write_y=self.write_y.to(device),
            is_exception=self.is_exception.to(device),
            query_x=self.query_x.to(device),
            query_y=self.query_y.to(device),
            family=self.family.to(device),
            theta=self.theta.to(device),
        )


def candidate_features(x: torch.Tensor) -> torch.Tensor:
    """Return scaled linear, cyclic interaction, and sine features, shape (..., 3, 4).

    Each feature is zero mean and unit variance for independent U[-2, 2]
    coordinates. Within a family the features are uncorrelated under that law.
    """
    if x.ndim == 0 or x.shape[-1] != INPUT_DIM:
        raise ValueError(f"Expected inputs with final dimension {INPUT_DIM}.")
    linear = x * (math.sqrt(3.0) / 2.0)
    interaction = x * torch.roll(x, shifts=-1, dims=-1) * 0.75
    periodic = torch.sin(math.pi * x) * math.sqrt(2.0)
    return torch.stack((linear, interaction, periodic), dim=-2)


def generate_mixed_rule_stream(
    seed: int,
    batch_size: int,
    *,
    family: int | None = None,
    exception_fraction: float = 0.25,
    num_writes: int = 32,
    num_queries: int = 32,
) -> MixedRuleStream:
    """Draw seeded streams with no family labels or exception flags in the writes.

    Independent raw inputs are uniform on [-2, 2]^4. A unit-norm coefficient
    vector gives each family's structural target unit population variance.
    The observed writes add Gaussian noise (std 0.05) and, at exactly
    round(num_writes * exception_fraction) random positions, independent
    residuals of magnitude 3 with random sign. Fresh same-marginal queries use
    noise-free structural targets. To score recall, query write_x at flagged
    positions and compare to the corresponding observed write_y.
    """
    if batch_size < 1 or num_writes < 1 or num_queries < 1:
        raise ValueError("batch_size, num_writes, and num_queries must be positive.")
    if family is not None and (not isinstance(family, int) or not 0 <= family < len(FAMILY_NAMES)):
        raise ValueError(f"family must be None or an integer in [0, {len(FAMILY_NAMES) - 1}].")
    if not 0.0 <= exception_fraction <= 1.0:
        raise ValueError("exception_fraction must be in [0, 1].")

    gen = _make_generator(seed)
    families = torch.randint(len(FAMILY_NAMES), (batch_size,), generator=gen, device="cpu")
    if family is not None:
        families.fill_(family)
    coefficients = _normalize(
        torch.randn((batch_size, INPUT_DIM), generator=gen, dtype=torch.float32, device="cpu")
    )
    num_points = num_writes + num_queries
    x = 4.0 * torch.rand(
        (batch_size, num_points, INPUT_DIM), generator=gen, dtype=torch.float32, device="cpu"
    ) - 2.0
    by_family = candidate_features(x)
    family_indices = families.view(-1, 1, 1, 1).expand(-1, num_points, 1, INPUT_DIM)
    features = by_family.gather(-2, family_indices).squeeze(-2)
    targets = (features * coefficients.unsqueeze(1)).sum(dim=-1, keepdim=True)

    shape = (batch_size, num_writes, 1)
    noise = NOISE_STD * torch.randn(shape, generator=gen, dtype=torch.float32, device="cpu")
    signs = 2 * torch.randint(2, shape, generator=gen, device="cpu") - 1
    n_exceptions = round(num_writes * exception_fraction)
    is_exception = torch.zeros((batch_size, num_writes), dtype=torch.bool, device="cpu")
    if n_exceptions:
        indices = torch.stack([
            torch.randperm(num_writes, generator=gen, device="cpu")[:n_exceptions]
            for _ in range(batch_size)
        ])
        is_exception.scatter_(1, indices, True)
    observed = targets[:, :num_writes] + noise
    observed = observed + EXCEPTION_MAGNITUDE * signs * is_exception.unsqueeze(-1)

    return MixedRuleStream(
        write_x=x[:, :num_writes].clone(memory_format=torch.contiguous_format),
        write_y=observed,
        is_exception=is_exception,
        query_x=x[:, num_writes:].clone(memory_format=torch.contiguous_format),
        query_y=targets[:, num_writes:],
        family=families,
        theta=coefficients,
    )
