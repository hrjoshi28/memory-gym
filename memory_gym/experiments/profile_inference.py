"""Profile fixed-magnitude corruptions when reading a frozen mixed-rule archive."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from memory_gym.experiments.mixed_rule_selection import predict_candidates
from memory_gym.experiments.structure_discovery import QUERIES, WRITES, _read_archive
from memory_gym.tasks.mixed_rule_stream import (
    EXCEPTION_MAGNITUDE,
    INPUT_DIM,
    MixedRuleStream,
    candidate_features,
    generate_mixed_rule_stream,
)

EVALUATION_SEED_START = 54000
RESTART_SEED = 9621
RESTARTS = 128
RETAINED_RESTARTS = 8
REFINEMENTS = 8
VARIATION_HALF_WIDTH = 1.0


@dataclass(frozen=True)
class ProfileFit:
    """Fitted coefficients, selected rule family, and shifts of that family."""

    coefficients: torch.Tensor
    family: torch.Tensor
    shifts: torch.Tensor


def optimal_corruption_shifts(
    residuals: torch.Tensor, *, amplitude: float, count: int | None,
) -> torch.Tensor:
    """Minimize SSE over shifts in {0, -amplitude, +amplitude} for fixed residuals.

    Assigning the nearer nonzero shift reduces the zero-shift SSE by
    2 * amplitude * abs(residual) - amplitude**2. Fixing the number of nonzero
    shifts selects the largest reductions; a free count takes positive ones.
    """
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Corruption amplitude must be positive and finite.")
    if count is None:
        return torch.where(residuals.abs() > amplitude / 2, residuals.sign() * amplitude, 0.0)
    if not 0 <= count <= residuals.shape[-1]:
        raise ValueError("Corruption count falls outside the observed history.")
    if count == 0:
        return torch.zeros_like(residuals)

    indices = residuals.abs().topk(count, dim=-1).indices
    selected = residuals.gather(-1, indices)
    magnitudes = torch.full_like(selected, amplitude)
    shifts = torch.where(selected >= 0, magnitudes, -magnitudes)
    return torch.zeros_like(residuals).scatter_(-1, indices, shifts)


def _profile(design, targets, coefficients, amplitude, count):
    residuals = targets.unsqueeze(-2) - coefficients @ design.mT
    shifts = optimal_corruption_shifts(residuals, amplitude=amplitude, count=count)
    return (residuals - shifts).square().sum(-1), shifts


def fit_profile_archive(
    write_x: torch.Tensor,
    write_y: torch.Tensor,
    *,
    count: int | None,
    amplitude: float = EXCEPTION_MAGNITUDE,
) -> ProfileFit:
    """Search the joint profile SSE over families and linear coefficients.

    Small subsets seed fixed-count or free-count alternating assignment and
    least-squares refinement. This searches local optima without a family tag
    or access to the realized corruption mask. It profiles latent assignments
    rather than marginalizing them.
    """
    if write_x.ndim != 3 or write_x.shape[-1] != INPUT_DIM:
        raise ValueError(f"Expected archived keys with shape (batch, writes, {INPUT_DIM}).")
    if write_y.shape != (*write_x.shape[:2], 1):
        raise ValueError("Expected one scalar response per archived key.")
    if not len(write_x) or write_x.shape[1] < INPUT_DIM:
        raise ValueError(f"The archive needs a nonempty batch with at least {INPUT_DIM} writes.")
    if write_x.dtype != write_y.dtype or write_x.device != write_y.device:
        raise ValueError("Keys and responses must share a dtype and device.")

    design = candidate_features(write_x).transpose(1, 2).contiguous()
    batch, families, writes, width = design.shape
    targets = write_y.squeeze(-1)[:, None, :].expand(batch, families, writes)
    generator = torch.Generator(device="cpu").manual_seed(RESTART_SEED)
    starts = torch.rand(RESTARTS, writes, generator=generator).topk(width, dim=-1).indices.to(design.device)

    examples = design[:, :, starts]
    responses = targets[:, :, starts].unsqueeze(-1)
    eye = torch.eye(width, device=design.device, dtype=design.dtype)
    seeds = torch.linalg.solve(examples.mT @ examples + 1e-3 * eye, examples.mT @ responses).squeeze(-1)
    scores, _ = _profile(design, targets, seeds, amplitude, count)
    best_indices = scores.topk(RETAINED_RESTARTS, dim=-1, largest=False).indices
    coefficients = seeds.gather(-2, best_indices[..., None].expand(-1, -1, -1, width))

    gram = design.mT @ design
    # A machine-scale ridge floor makes the projection usable on rank-deficient histories.
    ridge_scale = torch.finfo(design.dtype).eps * gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1)
    projection = torch.linalg.solve(gram + ridge_scale[..., None, None] * eye, design.mT)
    best_coefficients = coefficients
    best_scores, shifts = _profile(design, targets, coefficients, amplitude, count)
    for _ in range(REFINEMENTS):
        coefficients = (targets.unsqueeze(-2) - shifts) @ projection.mT
        scores, shifts = _profile(design, targets, coefficients, amplitude, count)
        improved = scores < best_scores
        best_coefficients = torch.where(improved[..., None], coefficients, best_coefficients)
        best_scores = torch.minimum(best_scores, scores)

    rank = best_scores.argmin(-1)
    best_by_family = best_coefficients.gather(-2, rank[..., None, None].expand(-1, -1, 1, width)).squeeze(-2)
    family = best_scores.amin(-1).argmin(-1)
    rows = torch.arange(batch, device=design.device)
    residuals = targets[rows, family] - (design[rows, family] @ best_by_family[rows, family, :, None]).squeeze(-1)
    return ProfileFit(
        best_by_family,
        family,
        optimal_corruption_shifts(residuals, amplitude=amplitude, count=count),
    )


def _variable_amplitude_responses(episode: MixedRuleStream, seed: int) -> torch.Tensor:
    # Keep the underlying history, corruption positions and noise. Independent
    # symmetric jitter on ±3 shifts makes their magnitude uniform in [2, 4].
    generator = torch.Generator(device="cpu").manual_seed(310000 + seed)
    jitter = 2 * torch.rand(episode.write_y.shape, generator=generator, dtype=episode.write_y.dtype) - 1
    return episode.write_y + VARIATION_HALF_WIDTH * jitter * episode.is_exception.unsqueeze(-1)


@torch.inference_mode()
def run_profile_diagnostic(
    device: torch.device, *, seed_count: int, batch_size: int,
) -> dict:
    """Re-score the same full archives with matched and misspecified readers."""
    if not 1 <= seed_count or not 1 <= batch_size:
        raise ValueError("Seed count and batch size must be positive.")

    rng = np.random.default_rng(5312)
    draws = rng.integers(0, seed_count, size=(3000, seed_count))
    method_names = ("huber_archive", "profile_known_count", "profile_unknown_count")
    worlds = []
    raw_bytes = 0
    for law, fraction in (("fixed_amplitude", 0.25), ("fixed_amplitude", 0.5), ("variable_amplitude", 0.5)):
        batches = []
        supplied_count = round(fraction * WRITES)
        for seed in range(EVALUATION_SEED_START, EVALUATION_SEED_START + seed_count):
            episode = generate_mixed_rule_stream(
                seed, batch_size, exception_fraction=fraction, num_writes=WRITES, num_queries=QUERIES,
            )
            write_y = episode.write_y
            if law == "variable_amplitude":
                write_y = _variable_amplitude_responses(episode, seed)
            raw_bytes = (episode.write_x.untyped_storage().nbytes() + write_y.untyped_storage().nbytes()) // batch_size
            episode = episode.to(device)
            x, y = episode.write_x, write_y.to(device)
            huber, huber_family, _ = _read_archive(x, y, episode.query_x)
            missing_mask_score = huber.new_tensor(0.0)
            rows = [torch.stack((
                (huber - episode.query_y).square().mean(),
                (huber_family == episode.family).float().mean(),
                missing_mask_score,
                missing_mask_score,
            ))]
            for count in (supplied_count, None):
                fit = fit_profile_archive(x, y, count=count)
                prediction = predict_candidates(episode.query_x, fit.coefficients).gather(
                    -1, fit.family[:, None, None].expand(-1, QUERIES, -1),
                )
                mask = fit.shifts != 0
                rows.append(torch.stack((
                    (prediction - episode.query_y).square().mean(),
                    (fit.family == episode.family).float().mean(),
                    (mask == episode.is_exception).all(-1).float().mean(),
                    mask.float().mean(),
                )))
            batches.append(torch.stack(rows).cpu().numpy())

        batch_values = np.stack(batches).astype(np.float64)
        method_rows = []
        for index, name in enumerate(method_names):
            mse, family_acc, mask_acc, estimated_corruption = batch_values[:, index].mean(0)
            fresh_delta = batch_values[:, index, 0] - batch_values[:, 0, 0]
            method_rows.append({
                "method": name,
                "fresh_mse": float(mse),
                "family_accuracy": float(family_acc),
                "exact_mask_accuracy": float(mask_acc) if index else None,
                "estimated_corruption_fraction": float(estimated_corruption) if index else None,
                "fresh_mse_delta_vs_huber_ci95": np.quantile(fresh_delta[draws].mean(1), (0.025, 0.975)).tolist(),
            })
        worlds.append({
            "corruption_law": law,
            "exception_fraction": fraction,
            "histories": seed_count * batch_size,
            "corruption_count": supplied_count,
            "rows": method_rows,
        })
    return {
        "seed_start": EVALUATION_SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "writes": WRITES,
        "fresh_queries": QUERIES,
        "raw_archive_bytes_per_history": raw_bytes,
        "profile_assumed_amplitude": EXCEPTION_MAGNITUDE,
        "variable_amplitude_range": [
            EXCEPTION_MAGNITUDE - VARIATION_HALF_WIDTH,
            EXCEPTION_MAGNITUDE + VARIATION_HALF_WIDTH,
        ],
        "profile_restarts": RESTARTS,
        "retained_restarts": RETAINED_RESTARTS,
        "profile_refinements": REFINEMENTS,
        "accounting": "Shared corruption-law settings and read-time work vary by reader. Persistent bytes cover the complete raw archive. Temporary workspace is outside that measurement.",
        "worlds": worlds,
    }
