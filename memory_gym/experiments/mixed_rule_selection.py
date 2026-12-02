"""Fit and compare candidate rule families using only observed writes."""

from __future__ import annotations

from math import isfinite

import torch

from memory_gym.tasks.mixed_rule_stream import candidate_features

EVIDENCE_FEATURES = (
    "mean_huber_loss",
    "mean_absolute_residual",
    "median_absolute_residual",
    "soft_inlier_fraction",
    "residual_rms",
)


def _validate_fit(
    x: torch.Tensor, y: torch.Tensor, ridge: float, iterations: int, threshold: float
) -> None:
    if x.ndim != 3 or x.shape[-1] != 4 or x.shape[1] == 0 or y.shape != (*x.shape[:2], 1):
        raise ValueError("Expected nonempty writes x[B,T,4] and y[B,T,1].")
    if x.dtype != y.dtype or x.device != y.device or not x.is_floating_point():
        raise ValueError("x and y must share a floating point dtype and device.")
    if not isfinite(ridge) or not isfinite(threshold) or ridge <= 0 or threshold <= 0 or iterations < 0:
        raise ValueError("Use a positive finite ridge and threshold and nonnegative iterations.")


def _fit_coefficients(
    design: torch.Tensor,
    targets: torch.Tensor,
    train_mask: torch.Tensor,
    ridge: float,
    iterations: int,
    threshold: float,
) -> torch.Tensor:
    # Scale the prior against mean weighted squared loss. In cross-validation
    # each fold has its own number of training observations.
    width = design.shape[-1]
    penalty = ridge * train_mask.sum(dim=-2, keepdim=True) * torch.eye(
        width, device=design.device, dtype=design.dtype
    )

    def solve(observation_weights: torch.Tensor) -> torch.Tensor:
        weighted_transpose = (design * observation_weights).transpose(-2, -1)
        return torch.linalg.solve(
            weighted_transpose @ design + penalty,
            weighted_transpose @ targets,
        )

    coefficients = solve(train_mask)
    epsilon = torch.finfo(design.dtype).eps
    for _ in range(iterations):
        residual = (design @ coefficients - targets).abs()
        weights = (threshold / residual.clamp_min(epsilon)).clamp(max=1.0)
        coefficients = solve(train_mask * weights)
    return coefficients


def _huber_loss(magnitude: torch.Tensor, threshold: float) -> torch.Tensor:
    quadratic = magnitude.clamp(max=threshold)
    return 0.5 * quadratic.square() + threshold * (magnitude - quadratic)


def fit_candidate_rules(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    ridge: float = 0.03,
    iterations: int = 4,
    threshold: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return batched Huber-IRLS coefficients and residual evidence per family.

    Inputs are raw writes of shape (batch, steps, 4) and (batch, steps, 1).
    The outputs are (batch, family, 4) and (batch, family, evidence).
    Evidence is ordered as in EVIDENCE_FEATURES. Minimizing the first feature
    provides a deterministic selector using the same fits as a learned router.
    """
    _validate_fit(x, y, ridge, iterations, threshold)

    design = candidate_features(x).transpose(1, 2)
    targets = y.unsqueeze(1)
    coefficients = _fit_coefficients(
        design, targets, torch.ones_like(targets), ridge, iterations, threshold
    )
    residual = (design @ coefficients - targets).abs().squeeze(-1)
    huber = _huber_loss(residual, threshold)
    epsilon = torch.finfo(x.dtype).eps
    evidence = torch.stack(
        (
            huber.mean(dim=-1),
            residual.mean(dim=-1),
            residual.median(dim=-1).values,
            torch.sigmoid(4 * (1 - residual / threshold)).mean(dim=-1),
            residual.square().mean(dim=-1).clamp_min(epsilon**2).sqrt(),
        ),
        dim=-1,
    )
    return coefficients.squeeze(-1), evidence


def predict_candidates(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Read every fitted candidate on raw inputs, returning (batch, steps, family)."""
    return torch.einsum("btkd,bkd->btk", candidate_features(x), weights)


def cross_validated_family(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    folds: int = 3,
    ridge: float = 0.03,
    iterations: int = 4,
    threshold: float = 0.35,
) -> torch.Tensor:
    """Select the family with lowest pooled interleaved held-out Huber loss."""
    _validate_fit(x, y, ridge, iterations, threshold)
    steps = x.shape[1]
    if not 2 <= folds <= steps:
        raise ValueError("Use at least two folds and no more folds than writes.")

    design = candidate_features(x).transpose(1, 2).unsqueeze(1)
    targets = y[:, None, None]
    fold_id = (torch.arange(steps, device=x.device) % folds).view(1, 1, 1, steps, 1)
    fold_range = torch.arange(folds, device=x.device).view(1, folds, 1, 1, 1)
    holdout = fold_id == fold_range
    coefficients = _fit_coefficients(
        design, targets, (~holdout).to(dtype=x.dtype), ridge, iterations, threshold
    )
    errors = _huber_loss((design @ coefficients - targets).abs(), threshold)
    # Every observed write contributes exactly once as a holdout, including
    # when the folds have unequal sizes.
    return errors.masked_fill(~holdout, 0).sum(dim=(1, 3, 4)).argmin(dim=-1)
