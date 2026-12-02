"""Learn which rule to keep, then test the hard writer on unseen histories."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from memory_gym.device import resolve_device, synchronize
from memory_gym.experiments.mixed_rule_memory import exact_hit_read, read_compiled, write_compiled
from memory_gym.experiments.mixed_rule_parallel import read_parallel, write_parallel
from memory_gym.experiments.mixed_rule_selection import (
    EVIDENCE_FEATURES,
    cross_validated_family,
    fit_candidate_rules,
    predict_candidates,
)
from memory_gym.tasks.mixed_rule_stream import FAMILY_NAMES, generate_mixed_rule_stream

PREFIX = 12
WRITES = 32
QUERIES = 48
FAMILIES = len(FAMILY_NAMES)
WORLD_FRACTIONS = (0.0, 0.25, 0.50)
TRAIN_FRACTIONS = (0.125, 0.25, 0.375, 0.50)
OBJECTIVES = {"learned_predict": 0.0, "learned_mixed": 0.75}
TIGHT_FIT = {"iterations": 10, "threshold": 0.15}
ROUTER_CONDITIONS = {
    f"{name}{suffix}": (evidence, mix)
    for suffix, evidence in (("", "default"), ("_tight", "tight"))
    for name, mix in OBJECTIVES.items()
}
BASELINE = "prefix_soft_inliers"
MIXTURE = "deferred_mixture_reader"
BUDGET = 256
LINEAR_SINE_COVARIANCE = -math.sqrt(6) / (2 * math.pi)


class EvidenceRouter(nn.Module):
    """Learn a distribution over the public rule library using query loss."""

    def __init__(self):
        super().__init__()
        width = FAMILIES * len(EVIDENCE_FEATURES)
        self.network = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, FAMILIES))

    def forward(self, evidence):
        # Log residual scales, then express each family's evidence relative to its peers.
        evidence = evidence.clamp_min(1e-4).log()
        relative = evidence - evidence.mean(dim=1, keepdim=True)
        return self.network(relative.flatten(1))


def _errors(pred, target, mask=None):
    errors = (pred - target).square().squeeze(-1)
    if mask is None:
        return errors.mean(dim=-1)
    return (errors * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)


def _read_archive(x, y, query):
    # More iterations than the shared prefix fits. The read-only baseline can
    # inspect the full stored block and override exact hits with raw responses.
    weights, evidence = fit_candidate_rules(x, y, iterations=12, threshold=0.2)
    family = evidence[:, :, 3].argmax(dim=-1)
    pred = predict_candidates(query, weights).gather(
        -1, family[:, None, None].expand(-1, query.shape[1], -1),
    )
    rows = torch.arange(len(family), device=family.device)
    return exact_hit_read(x, y, query, pred), family, weights[rows, family]


def _population_terms(theta, true_family, family, rule):
    same = family == true_family
    both_noninteraction = (family != 1) & (true_family != 1)
    c = torch.where(same, 1.0, torch.where(both_noninteraction, LINEAR_SINE_COVARIANCE, 0.0))
    approximation = (1.0 - c.square()) * theta.square().sum(-1)
    estimation = (rule - c[:, None] * theta).square().sum(-1)
    return approximation, estimation


def _mixture_population_mse(theta, true_family, weighted_rules):
    c = LINEAR_SINE_COVARIANCE
    covariance = theta.new_tensor(((1, 0, c), (0, 1, 0), (c, 0, 1)))
    cross = (weighted_rules * theta[:, None]).sum(-1)
    target_inner = (cross * covariance[true_family]).sum(-1)
    fitting_inner = ((covariance @ weighted_rules) * weighted_rules).sum(dim=(-1, -2))
    return theta.square().sum(-1) - 2 * target_inner + fitting_inner


def _counterfactuals(episode, prefix_weights):
    count = len(episode.write_x)
    family = torch.arange(FAMILIES, device=episode.write_x.device).repeat(count)
    x = episode.write_x.repeat_interleave(FAMILIES, dim=0)
    y = episode.write_y.repeat_interleave(FAMILIES, dim=0)
    weights = prefix_weights.repeat_interleave(FAMILIES, dim=0)
    state = write_compiled(x, y, family, weights, PREFIX)
    fresh = read_compiled(state, episode.query_x.repeat_interleave(FAMILIES, dim=0))
    recall = read_compiled(state, x)
    clean_loss = _errors(fresh, episode.query_y.repeat_interleave(FAMILIES, dim=0))
    recall_loss = _errors(recall, y, episode.is_exception.repeat_interleave(FAMILIES, dim=0))
    return clean_loss.reshape(count, FAMILIES), recall_loss.reshape(count, FAMILIES)


def _episode(seed, batch, fraction, device):
    return generate_mixed_rule_stream(
        seed, batch, exception_fraction=fraction, num_writes=WRITES, num_queries=QUERIES,
    ).to(device)


def _prefix_fits(x, y):
    weights, evidence = fit_candidate_rules(x, y)
    _, tight_evidence = fit_candidate_rules(x, y, **TIGHT_FIT)
    return weights, {"default": evidence, "tight": tight_evidence}


def train_routers(device, batch_count, batch_size, epochs, router_seed):
    features, clean, recall = defaultdict(list), [], []
    # These branches produce task-supervision targets offline. The deployed
    # writer keeps only the chosen branch and receives raw writes alone.
    with torch.no_grad():
        for i in range(batch_count):
            episode = _episode(41000 + i, batch_size, TRAIN_FRACTIONS[i % len(TRAIN_FRACTIONS)], device)
            weights, evidence = _prefix_fits(episode.write_x[:, :PREFIX], episode.write_y[:, :PREFIX])
            clean_loss, recall_loss = _counterfactuals(episode, weights)
            for name, stats in evidence.items():
                features[name].append(stats)
            clean.append(clean_loss)
            recall.append(recall_loss)
    features = {name: torch.cat(batches) for name, batches in features.items()}
    clean = torch.cat(clean)
    recall = torch.cat(recall)

    routers = {}
    training = {}
    for name, (evidence_name, mix) in ROUTER_CONDITIONS.items():
        inputs = features[evidence_name]
        torch.manual_seed(router_seed)
        router = EvidenceRouter().to(device)
        optimizer = torch.optim.AdamW(router.parameters(), lr=0.002, weight_decay=0.01)
        losses = clean * (1 - mix) + recall * mix
        # Subtract the per-history minimum. It leaves the expected-risk
        # gradient unchanged and makes the training diagnostic excess loss.
        regret = losses - losses.min(dim=-1, keepdim=True).values
        generator = torch.Generator().manual_seed(router_seed + 1)
        for _ in range(epochs):
            permutation = torch.randperm(len(inputs), generator=generator)
            for index_cpu in permutation.split(256):
                index = index_cpu.to(device)
                probs = router(inputs[index]).softmax(-1)
                loss = (probs * regret[index]).sum(-1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            probs = router(inputs).softmax(-1)
            training[name] = {
                "prefix_evidence": evidence_name,
                "target_exception_query_share": mix,
                "final_expected_training_regret": (probs * regret).sum(-1).mean().item(),
            }
        routers[name] = router.eval()
    return routers, training


@torch.no_grad()
def evaluate_routers(device, routers, seed_start, batch_count, batch_size):
    worlds = []
    n_params = sum(p.numel() * p.element_size() for p in next(iter(routers.values())).parameters())
    storage = {}
    for fraction in WORLD_FRACTIONS:
        values = defaultdict(list)
        truth = []
        for seed in range(seed_start, seed_start + batch_count):
            episode = _episode(seed, batch_size, fraction, device)
            writes, targets = episode.write_x, episode.write_y
            prefix_x = writes[:, :PREFIX].clone(memory_format=torch.contiguous_format)
            prefix_y = targets[:, :PREFIX].clone(memory_format=torch.contiguous_format)
            prefix_bytes = (prefix_x.untyped_storage().nbytes() + prefix_y.untyped_storage().nbytes()) // batch_size
            prefix_weights, evidence_bank = _prefix_fits(prefix_x, prefix_y)
            evidence, strong_evidence = evidence_bank["default"], evidence_bank["tight"]
            # One prospectively defined score per selector. The stronger fit
            # varies the selection rule only; its picked branch uses the same
            # common writer initialization as every other selector.
            choices = {
                "fixed_linear": torch.full_like(episode.family, 0),
                "fixed_interaction": torch.full_like(episode.family, 1),
                "fixed_periodic": torch.full_like(episode.family, 2),
                "prefix_huber": evidence[:, :, 0].argmin(dim=-1),
                "prefix_median": evidence[:, :, 2].argmin(dim=-1),
                BASELINE: evidence[:, :, 3].argmax(dim=-1),
                "prefix_cv": cross_validated_family(prefix_x, prefix_y),
                "prefix_tighter_median": strong_evidence[:, :, 2].argmin(dim=-1),
                "prefix_tighter_soft_inliers": strong_evidence[:, :, 3].argmax(dim=-1),
                "tagged_family": episode.family,
            }
            choices.update({
                name: router(evidence_bank[ROUTER_CONDITIONS[name][0]]).argmax(-1)
                for name, router in routers.items()
            })
            names = list(choices)
            selected = torch.stack(list(choices.values()), dim=1).flatten()
            # Vectorize independent writers for throughput. Each row still
            # writes one selected state and sees only its own raw observations.
            n = len(names)
            all_x = writes.repeat_interleave(n, dim=0)
            all_y = targets.repeat_interleave(n, dim=0)
            frozen = write_compiled(all_x, all_y, selected, prefix_weights.repeat_interleave(n, dim=0), PREFIX)
            all_query = episode.query_x.repeat_interleave(n, dim=0)
            joined = read_compiled(frozen, torch.cat((all_query, all_x), dim=1))
            fresh, recall = joined.split((QUERIES, WRITES), dim=1)
            route, fit = _population_terms(
                episode.theta.repeat_interleave(n, dim=0),
                episode.family.repeat_interleave(n), frozen.family, frozen.rule,
            )
            clean = _errors(fresh, episode.query_y.repeat_interleave(n, dim=0))
            exception = _errors(recall, all_y, episode.is_exception.repeat_interleave(n, dim=0))
            metrics = torch.stack((clean, exception, route, fit, selected.float()), dim=-1)
            batch_metrics = metrics.reshape(batch_size, n, -1).cpu()
            for i, name in enumerate(names):
                values[name].append(batch_metrics[:, i])
                storage[name] = {
                    "max_persistent_bytes_per_history": max(prefix_bytes, frozen.bytes_per_history()),
                    "final_bytes_per_history": frozen.bytes_per_history(),
                    "shared_learned_parameter_bytes": n_params if name in routers else 0,
                }

            parallel = write_parallel(writes, targets, PREFIX, prefix_weights, evidence)
            joined, family, rule = read_parallel(parallel, torch.cat((episode.query_x, writes), dim=1))
            fresh, recall = joined.split((QUERIES, WRITES), dim=1)
            clean = _errors(fresh, episode.query_y)
            exception = _errors(recall, targets, episode.is_exception)
            route, fit = _population_terms(episode.theta, episode.family, family, rule)
            values["deferred_three_rules"].append(
                torch.stack((clean, exception, route, fit, family.float()), -1).cpu()
            )
            storage["deferred_three_rules"] = {
                "max_persistent_bytes_per_history": max(prefix_bytes, parallel.bytes_per_history()),
                "final_bytes_per_history": parallel.bytes_per_history(),
                "shared_learned_parameter_bytes": 0,
            }

            # A read-only intervention on the very same frozen parallel state.
            weights = parallel.score.softmax(dim=-1)
            weighted_rules = weights[:, :, None] * parallel.rules
            predictions = predict_candidates(torch.cat((episode.query_x, writes), dim=1), weighted_rules)
            mixture = predictions.sum(dim=-1, keepdim=True)
            fresh, recall = mixture.split((QUERIES, WRITES), dim=1)
            population = _mixture_population_mse(episode.theta, episode.family, weighted_rules)
            values[MIXTURE].append(torch.stack((
                _errors(fresh, episode.query_y), _errors(recall, targets, episode.is_exception),
                population, torch.zeros_like(population), family.float(),
            ), -1).cpu())
            storage[MIXTURE] = storage["deferred_three_rules"]

            for name, slots in (("fifo_12", 12), ("archive_32", 32)):
                cache_x = writes[:, -slots:].clone(memory_format=torch.contiguous_format)
                cache_y = targets[:, -slots:].clone(memory_format=torch.contiguous_format)
                joined, family, rule = _read_archive(cache_x, cache_y, torch.cat((episode.query_x, writes), dim=1))
                fresh, recall = joined.split((QUERIES, WRITES), dim=1)
                clean = _errors(fresh, episode.query_y)
                exception = _errors(recall, targets, episode.is_exception)
                route, fit = _population_terms(episode.theta, episode.family, family, rule)
                values[name].append(torch.stack((clean, exception, route, fit, family.float()), -1).cpu())
                cache_bytes = (cache_x.untyped_storage().nbytes() + cache_y.untyped_storage().nbytes()) // batch_size
                storage[name] = {
                    "max_persistent_bytes_per_history": cache_bytes,
                    "final_bytes_per_history": cache_bytes,
                    "shared_learned_parameter_bytes": 0,
                }
            truth.append(episode.family.cpu())

        truth_array = torch.stack(truth).numpy()
        arrays = {name: torch.stack(entries).numpy().astype(np.float64) for name, entries in values.items()}
        resample = np.random.default_rng(5313).integers(0, batch_count, size=(3000, batch_count))
        rows = []
        for name, array in arrays.items():
            mean = array.mean(axis=(0, 1))
            correct = array[:, :, 4] == truth_array
            diff = (array[:, :, :2] - arrays[BASELINE][:, :, :2]).mean(axis=1)
            ci = np.quantile(diff[resample].mean(axis=1), (0.025, 0.975), axis=0)
            paired_accuracy = (correct.astype(float) - (arrays[BASELINE][:, :, 4] == truth_array)).mean(axis=1)
            acc_ci = np.quantile(paired_accuracy[resample].mean(axis=1), (0.025, 0.975))
            rows.append({
                "operator": name, **storage[name],
                "within_persistent_budget": storage[name]["max_persistent_bytes_per_history"] <= BUDGET,
                "family_accuracy": float(correct.mean()) if name != MIXTURE else None,
                "family_accuracy_delta_vs_soft_inliers_ci95": acc_ci.tolist() if name != MIXTURE else None,
                "family_accuracy_by_true_family": {
                    family_name: float(correct[truth_array == i].mean())
                    for i, family_name in enumerate(FAMILY_NAMES) if name != MIXTURE and (truth_array == i).any()
                },
                "new_key_mse": float(mean[0]),
                "exception_mse": float(mean[1]) if fraction else None,
                "exact_clean_population_mse": float(mean[2] + mean[3]),
                "routing_projection_mse": float(mean[2]) if name != MIXTURE else None,
                "coefficient_estimation_mse": float(mean[3]) if name != MIXTURE else None,
                "new_key_delta_vs_soft_inliers_ci95": ci[:, 0].tolist(),
                "exception_delta_vs_soft_inliers_ci95": ci[:, 1].tolist() if fraction else None,
            })
        same_writer_delta = (arrays[MIXTURE][:, :, :2] - arrays["deferred_three_rules"][:, :, :2]).mean(axis=1)
        same_writer_ci = np.quantile(same_writer_delta[resample].mean(axis=1), (0.025, 0.975), axis=0)
        matched = {}
        for name in routers:
            reference = "prefix_tighter_median" if ROUTER_CONDITIONS[name][0] == "tight" else "prefix_median"
            delta = (arrays[name][:, :, :2] - arrays[reference][:, :, :2]).mean(axis=1)
            interval = np.quantile(delta[resample].mean(axis=1), (0.025, 0.975), axis=0)
            matched[name] = {
                "preset": reference,
                "new_key_mse_delta": float(delta[:, 0].mean()),
                "new_key_mse_ci95": interval[:, 0].tolist(),
                "exception_mse_delta": float(delta[:, 1].mean()) if fraction else None,
                "exception_mse_ci95": interval[:, 1].tolist() if fraction else None,
            }
        worlds.append({
            "exception_fraction": fraction,
            "histories": batch_count * batch_size,
            "rows": rows,
            "matched_learned_minus_median": matched,
            "mixture_minus_hard_same_state": {
                "new_key_mse_delta": float(same_writer_delta[:, 0].mean()),
                "new_key_mse_ci95": same_writer_ci[:, 0].tolist(),
                "exception_mse_delta": float(same_writer_delta[:, 1].mean()) if fraction else None,
                "exception_mse_ci95": same_writer_ci[:, 1].tolist() if fraction else None,
            },
        })
    return worlds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--train-batches", type=int, default=96)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--router-seed", type=int, default=1857)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-cpu", action="store_true")
    args = parser.parse_args(argv)
    if min(args.train_batches, args.batch_size, args.epochs) < 1 or args.eval_batches < 2:
        parser.error("Use at least two evaluation batches and positive training batches, batch size, and epochs.")
    if args.train_batches > 13000:
        parser.error("Training seeds must precede evaluation seeds.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study.")
    start = perf_counter()
    routers, training = train_routers(device, args.train_batches, args.batch_size, args.epochs, args.router_seed)
    worlds = evaluate_routers(device, routers, 54000, args.eval_batches, args.batch_size)
    synchronize(device)
    results = {
        "meta": {
            "utc_timestamp": datetime.now(timezone.utc).isoformat(), "device": str(device),
            "torch": torch.__version__, "mps_cpu_fallback": "0" if device.type == "mps" else None,
            "training_histories": args.train_batches * args.batch_size,
            "train_batch_count": args.train_batches, "train_seed_start": 41000,
            "eval_batch_count": args.eval_batches, "eval_seed_start": 54000,
            "epochs": args.epochs, "router_seed": args.router_seed, "batch_size": args.batch_size,
            "prefix_writes": PREFIX, "writes": WRITES, "fresh_queries": QUERIES,
            "persistent_budget_bytes": BUDGET, "family_names": FAMILY_NAMES,
            "tight_evidence_fit": TIGHT_FIT,
            "train_exception_fractions": TRAIN_FRACTIONS, "runtime_seconds": perf_counter() - start,
        },
        "training": training, "worlds": worlds,
    }
    if args.verify_cpu and device.type != "cpu":
        cpu_routers = {name: router.to("cpu") for name, router in routers.items()}
        reference = evaluate_routers(torch.device("cpu"), cpu_routers, 54000, args.eval_batches, args.batch_size)
        max_gaps = {}
        for metric in ("family_accuracy", "new_key_mse", "exception_mse", "routing_projection_mse",
                       "coefficient_estimation_mse", "exact_clean_population_mse"):
            gaps = []
            for world, cpu_world in zip(worlds, reference, strict=True):
                for row, cpu_row in zip(world["rows"], cpu_world["rows"], strict=True):
                    assert row["operator"] == cpu_row["operator"]
                    assert row["max_persistent_bytes_per_history"] == cpu_row["max_persistent_bytes_per_history"]
                    if row[metric] is not None:
                        gaps.append(abs(row[metric] - cpu_row[metric]))
            max_gaps[metric] = max(gaps)
        tolerance = 1e-5
        if any(gap > tolerance for gap in max_gaps.values()):
            raise AssertionError(f"Frozen accelerator routers disagree with CPU: {max_gaps}")
        results["cpu_reference"] = {
            "frozen_mps_router": device.type == "mps",
            "absolute_tolerance": tolerance,
            "max_absolute_mean_gaps": max_gaps,
        }
    encoded = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Structure discovery on {device} → {args.output}")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
