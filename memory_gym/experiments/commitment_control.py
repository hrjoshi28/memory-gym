"""Review controls for decision timing and symmetric covariance storage."""

from __future__ import annotations

import numpy as np
import torch

from memory_gym.experiments.mixed_rule_parallel import (
    read_parallel,
    read_parallel_mixture,
    write_packed_parallel,
    write_parallel_with_decisions,
)
from memory_gym.experiments.mixed_rule_selection import fit_candidate_rules
from memory_gym.experiments.structure_discovery import PREFIX, QUERIES, WRITES, _population_terms
from memory_gym.tasks.mixed_rule_stream import generate_mixed_rule_stream

DECISION_TIMES = (12, 16, 20, 24, 32)
SEED_START = 54000


def _paired_interval(first, second, bootstrap):
    if bootstrap is None:
        return None
    return np.quantile((first - second)[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()


def _errors(prediction, target, mask=None):
    squared = (prediction - target).square().squeeze(-1)
    return squared.mean() if mask is None else (squared * mask).sum() / mask.sum()


@torch.inference_mode()
def run_commitment_control(device: torch.device, *, seed_count: int, batch_size: int) -> dict:
    """Vary when a family is selected while every candidate sees every write."""
    if seed_count < 1 or batch_size < 1:
        raise ValueError("Seed count and batch size must be positive.")
    bootstrap = (
        np.random.default_rng(410).integers(0, seed_count, (4000, seed_count))
        if seed_count > 1 else None
    )
    worlds = []
    for fraction in (0.25, 0.50):
        timing_rows = []
        packing_rows = []
        parity_rows = []
        bytes_by_variant = None
        prefix_bytes = 0
        for seed in range(SEED_START, SEED_START + seed_count):
            episode = generate_mixed_rule_stream(
                seed, batch_size, exception_fraction=fraction,
                num_writes=WRITES, num_queries=QUERIES,
            ).to(device)
            x, y = episode.write_x, episode.write_y
            prefix_x = x[:, :PREFIX].clone(memory_format=torch.contiguous_format)
            prefix_y = y[:, :PREFIX].clone(memory_format=torch.contiguous_format)
            prefix_bytes = (prefix_x.untyped_storage().nbytes() + prefix_y.untyped_storage().nbytes()) // batch_size
            prefix_weights, prefix_evidence = fit_candidate_rules(prefix_x, prefix_y)
            del prefix_x, prefix_y
            final, tags = write_parallel_with_decisions(
                x, y, PREFIX, prefix_weights, prefix_evidence, decision_times=DECISION_TIMES,
            )
            timing = []
            for t in DECISION_TIMES:
                # Tags for distinct policy variants are evaluator telemetry. A
                # single deployed comparison needs one of them, or the final score.
                pred, family, rule = read_parallel(final, episode.query_x, tags[t])
                route, fit = _population_terms(episode.theta, episode.family, family, rule)
                timing.append(torch.stack((
                    (family == episode.family).float().mean(),
                    _errors(pred, episode.query_y),
                    route.mean(),
                    fit.mean(),
                )))
            timing_rows.append(torch.stack(timing))

            packed = write_packed_parallel(x, y, PREFIX, prefix_weights, prefix_evidence)
            hybrid = write_packed_parallel(x, y, PREFIX, prefix_weights, prefix_evidence, record_slots=3)
            query = torch.cat((episode.query_x, x), dim=1)
            packing = []
            predictions = []
            for state in (final, packed, hybrid):
                pred = read_parallel_mixture(state, query)
                fresh, recall = pred.split((QUERIES, WRITES), dim=1)
                predictions.append(fresh)
                packing.append(torch.stack((
                    _errors(fresh, episode.query_y),
                    _errors(recall, y, episode.is_exception),
                )))
            packing_rows.append(torch.stack(packing))
            matches = (x[:, :, None] == hybrid.keys[:, None]).all(-1).any(-1)
            parity_rows.append(torch.stack((
                (final.rules - packed.rules).abs().max(),
                (final.score - packed.score).abs().max(),
                (predictions[0] - predictions[1]).abs().max(),
                (final.score.argmax(-1) == packed.score.argmax(-1)).float().mean(),
                (packed.rules - hybrid.rules).abs().max(),
                (packed.score - hybrid.score).abs().max(),
                (matches & episode.is_exception).sum() / episode.is_exception.sum(),
            )))
            variant_bytes = (
                final.bytes_per_history(), packed.bytes_per_history(), hybrid.bytes_per_history(),
            )
            if bytes_by_variant is not None and variant_bytes != bytes_by_variant:
                raise RuntimeError("Persistent payload varied between paired episodes.")
            bytes_by_variant = variant_bytes

        timing = torch.stack(timing_rows).cpu().numpy().astype(np.float64)
        packing = torch.stack(packing_rows).cpu().numpy().astype(np.float64)
        parity = torch.stack(parity_rows).cpu().numpy().astype(np.float64)
        dense_bytes, packed_bytes, hybrid_bytes = bytes_by_variant
        timing_summary = []
        for i, t in enumerate(DECISION_TIMES):
            acc, mse, route, fit = timing[:, i].mean(axis=0).tolist()
            tag_bytes = tags[t].untyped_storage().nbytes() // batch_size if t < WRITES else 0
            timing_summary.append({
                "decision_after_writes": t,
                "final_rule_state_bytes": dense_bytes,
                "stored_decision_bytes": tag_bytes,
                "max_persistent_bytes_per_history": max(prefix_bytes, dense_bytes + tag_bytes),
                "family_accuracy": acc,
                "fresh_mse": mse,
                "family_choice_error": route,
                "coefficient_error": fit,
                "fresh_mse_delta_vs_first_decision_ci95": _paired_interval(
                    timing[:, i, 1], timing[:, 0, 1], bootstrap,
                ),
            })
        packing_summary = []
        for i, (name, state_bytes, slots) in enumerate((
            ("dense", dense_bytes, 0),
            ("symmetric_packed", packed_bytes, 0),
            ("symmetric_packed_with_records", hybrid_bytes, 3),
        )):
            fresh, recall = packing[:, i].mean(axis=0).tolist()
            packing_summary.append({
                "operator": name,
                "record_slots": slots,
                "post_prefix_bytes_per_history": state_bytes,
                "max_persistent_bytes_per_history": max(prefix_bytes, state_bytes),
                "fresh_mse": fresh,
                "exception_recall_mse": recall,
                "exception_recall_mse_delta_vs_dense_ci95": _paired_interval(
                    packing[:, i, 1], packing[:, 0, 1], bootstrap,
                ),
            })
        worlds.append({
            "exception_fraction": fraction,
            "histories": seed_count * batch_size,
            "prefix_bytes_per_history": prefix_bytes,
            "timing": timing_summary,
            "packing": packing_summary,
            "packing_parity": {
                "max_absolute_rule_difference": float(parity[:, 0].max()),
                "max_absolute_score_difference": float(parity[:, 1].max()),
                "max_absolute_fresh_prediction_difference": float(parity[:, 2].max()),
                "hard_family_agreement": float(parity[:, 3].mean()),
                "max_absolute_rule_difference_caused_by_record_slots": float(parity[:, 4].max()),
                "max_absolute_score_difference_caused_by_record_slots": float(parity[:, 5].max()),
                "exception_record_hit_fraction": float(parity[:, 6].mean()),
            },
        })
    return {
        "seed_start": SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "writes": WRITES,
        "fresh_queries": QUERIES,
        "decision_times": list(DECISION_TIMES),
        "accounting": (
            "Physical tensor payload between writes. Matrix expansion, prefix fitting, "
            "and scoring telemetry are temporary workspace."
        ),
        "worlds": worlds,
    }
