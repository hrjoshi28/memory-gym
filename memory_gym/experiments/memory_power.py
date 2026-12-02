"""Run the packed capacity control and a paired M4 reader/update comparison.

Example:
    python -m memory_gym.experiments.memory_power --device mps --verify-cpu
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from memory_gym.device import resolve_device, synchronize
from memory_gym.experiments.packed_capacity import (
    run_hidden_support_capacity,
    run_packed_capacity,
)
from memory_gym.operators.attention import SoftmaxAttentionMemory
from memory_gym.operators.phase05 import OnlineRidgeRegressionMemory
from memory_gym.operators.structural_episodic import StructuralEpisodicMemory
from memory_gym.tasks.generators import generate_m4_latent_world

DIM = 8
WRITES = 32
BUDGET_BYTES = 1024
FRACTIONS = (0.0, 0.25, 0.50)
ROBUST_ITERATIONS = 12


def _write_cache(keys, values, slots):
    state = {
        "keys": keys.new_empty((keys.shape[0], slots, keys.shape[-1])),
        "values": values.new_empty((values.shape[0], slots, values.shape[-1])),
    }
    for i, (key, value) in enumerate(zip(keys.unbind(1), values.unbind(1))):
        state["keys"][:, i % slots].copy_(key)
        state["values"][:, i % slots].copy_(value)
    return state


def _state_bytes(state, batch_size):
    buffers = {}
    for tensor in state.values():
        if isinstance(tensor, torch.Tensor):
            buffer = tensor.untyped_storage()
            buffers[buffer.data_ptr()] = buffer.nbytes()
    return sum(buffers.values()) // batch_size


def _exact_or(state, queries, predictions):
    matches = (queries[:, :, None] == state["keys"][:, None]).all(dim=-1)
    values = matches.to(queries.dtype) @ state["values"]
    return torch.where(matches.any(dim=-1, keepdim=True), values, predictions)


def _fit_cache(state, ridge, huber_threshold=None):
    design = F.pad(state["keys"], (0, 1), value=1)
    values = state["values"]
    penalty = ridge * torch.eye(design.shape[-1], dtype=design.dtype, device=design.device)
    weights = torch.ones_like(values[..., :1])

    def fit(weights):
        weighted_t = (weights * design).mT
        return torch.linalg.solve(weighted_t @ design + penalty, weighted_t @ values)

    coefficients = fit(weights)
    if huber_threshold is not None:
        for _ in range(ROBUST_ITERATIONS):
            residual = torch.linalg.vector_norm(design @ coefficients - values, dim=-1, keepdim=True)
            weights = (huber_threshold / residual.clamp_min(1e-8)).clamp(max=1.0)
            coefficients = fit(weights)
    return coefficients


def _timed(device, operation, *args):
    synchronize(device)
    start = perf_counter()
    result = operation(*args)
    synchronize(device)
    return result, (perf_counter() - start) * 1000


def _cache_predict(state, queries, attention, coefficients):
    if coefficients is None:
        normalized = {"keys": F.normalize(state["keys"], dim=-1), "values": state["values"]}
        predictions = attention.retrieve_batch(normalized, F.normalize(queries, dim=-1))
    else:
        predictions = F.pad(queries, (0, 1), value=1) @ coefficients
    return _exact_or(state, queries, predictions)


@torch.inference_mode()
def run_m4(device: torch.device, seeds: range, batch_size: int) -> dict:
    attention = SoftmaxAttentionMemory(DIM, DIM, beta=8.0).to(device)
    ridge = OnlineRidgeRegressionMemory(DIM, DIM, use_bias=True).to(device)
    hybrid = StructuralEpisodicMemory(DIM, DIM, episodic_slots=6).to(device)
    threshold = 3.5 * hybrid.residual_threshold
    outputs = []

    for fraction in FRACTIONS:
        errors = defaultdict(list)
        times = defaultdict(list)
        sizes = {}
        worst_ridge_gap = 0.0
        for seed in (seeds.start - 1, *seeds):
            episode = generate_m4_latent_world(
                batch_size=batch_size, num_train=WRITES, num_test_id=32, num_test_ood=64,
                key_dim=DIM, value_dim=DIM, world="linear_with_exceptions",
                exception_frac=fraction, seed=seed,
            ).to(device)
            keys, values, queries = episode.write_keys, episode.write_values, episode.query_keys
            seen = episode.query_masks["seen_exception" if fraction else "seen_structural"]
            unseen = episode.query_masks["unseen_ood"]
            ridge_state, ridge_write = _timed(device, ridge.write_sequence, keys, values)
            hybrid_state, hybrid_write = _timed(device, hybrid.write_sequence, keys, values)
            ridge_pred, ridge_read = _timed(device, ridge.retrieve_batch, ridge_state, queries)
            hybrid_pred, hybrid_read = _timed(device, hybrid.retrieve_batch, hybrid_state, queries)
            variants = [
                ("online_ridge", ridge_state, ridge_pred, (ridge_write, 0.0, ridge_read)),
                ("rule_residuals", hybrid_state, hybrid_pred, (hybrid_write, 0.0, hybrid_read)),
            ]
            for prefix, slots in (("fifo", 16), ("full", WRITES)):
                cache, write_ms = _timed(device, _write_cache, keys, values, slots)
                for reader, fit_args in (("lookup", None), ("ridge", (ridge.rls_ridge,)),
                                         ("huber", (ridge.rls_ridge, threshold))):
                    coeff, fit_ms = (None, 0.0) if fit_args is None else _timed(
                        device, _fit_cache, cache, *fit_args,
                    )
                    pred, query_ms = _timed(device, _cache_predict, cache, queries, attention, coeff)
                    variants.append((f"{prefix}_{reader}", cache, pred, (write_ms, fit_ms, query_ms)))
                    if prefix == "full" and reader == "ridge":
                        refit = F.pad(queries, (0, 1), value=1) @ coeff
                        worst_ridge_gap = max(worst_ridge_gap, (refit - ridge_pred).abs().max().item())

            if seed < seeds.start:
                continue
            for name, state, predictions, elapsed in variants:
                sizes[name] = _state_bytes(state, batch_size)
                error = (predictions - episode.query_targets).square().mean(dim=-1)
                seen_mean = (error * seen).sum() / seen.sum()
                unseen_mean = (error * unseen).sum() / unseen.sum()
                errors[name].append(torch.stack((seen_mean, unseen_mean)))
                times[name].append(elapsed)

        if worst_ridge_gap > 1e-4:
            raise AssertionError(f"Replay and online ridge disagree by {worst_ridge_gap:g}.")
        records = {name: torch.stack(values).cpu().numpy().astype(np.float64)
                   for name, values in errors.items()}
        means = {name: values.mean(axis=0) for name, values in records.items()}
        bootstrap = np.random.default_rng(1827).integers(0, len(seeds), size=(4000, len(seeds)))
        rows = []
        for name, values in records.items():
            difference = records["rule_residuals"] - values
            ci = np.quantile(difference[bootstrap].mean(axis=1), (0.025, 0.975), axis=0)
            write_ms, prep_ms, read_ms = np.median(times[name], axis=0)
            rows.append({
                "operator": name, "persistent_bytes": sizes[name],
                "within_budget": sizes[name] <= BUDGET_BYTES,
                "seen_mse": float(means[name][0]), "unseen_ood_mse": float(means[name][1]),
                "hybrid_minus_operator_seen_ci95": ci[:, 0].tolist(),
                "hybrid_minus_operator_unseen_ci95": ci[:, 1].tolist(),
                "median_write_ms_per_batch": float(write_ms),
                "median_read_preparation_ms_per_batch": float(prep_ms),
                "median_queries_ms_per_batch": float(read_ms),
            })

        crossovers = {}
        if fraction:
            for reader in ("full_ridge", "full_huber"):
                difference = records[reader] - records["rule_residuals"]
                seen_delta, unseen_delta = difference.mean(axis=0)
                if seen_delta < 0 < unseen_delta:
                    bootstrap_seen, bootstrap_unseen = difference[bootstrap].mean(axis=1).T
                    valid = (bootstrap_seen < 0) & (bootstrap_unseen > 0)
                    crossovers[reader] = {
                        "exception_query_share": float(unseen_delta / (unseen_delta - seen_delta)),
                        "bootstrap_draws_with_crossing": int(valid.sum()),
                    }
                    if valid.all():
                        roots = bootstrap_unseen / (bootstrap_unseen - bootstrap_seen)
                        crossovers[reader]["ci95"] = np.quantile(roots, (0.025, 0.975)).tolist()

        outputs.append({
            "exception_fraction": fraction,
            "histories": len(seeds) * batch_size,
            "seen_queries": "exceptions" if fraction else "clean writes",
            "row_budget_bytes": BUDGET_BYTES,
            "max_abs_online_ridge_vs_replay": worst_ridge_gap,
            "full_archive_crossovers": crossovers,
            "rows": rows,
        })

    return {
        "seed_start": seeds.start, "seed_count": len(seeds), "histories_per_seed": batch_size,
        "writes_per_history": WRITES, "key_dim": DIM, "value_dim": DIM,
        "huber_threshold": threshold, "huber_iterations": ROBUST_ITERATIONS,
        "ood_queries_per_history": 64, "id_queries_per_history": 32,
        "worlds": outputs,
    }


def _verify_cpu(packed, hidden_support, benchmark, seeds, batch_size):
    device = torch.device("cpu")
    if run_packed_capacity(device) != packed:
        raise AssertionError("CPU and accelerator packed counts differ.")
    if run_hidden_support_capacity(device) != hidden_support:
        raise AssertionError("CPU and accelerator hidden-support counts differ.")
    reference = run_m4(device, seeds, batch_size)
    compared = ("seen_mse", "unseen_ood_mse")
    max_gap = 0.0
    for a, b in zip(benchmark["worlds"], reference["worlds"], strict=True):
        for row, ref in zip(a["rows"], b["rows"], strict=True):
            assert (row["operator"], row["persistent_bytes"]) == (ref["operator"], ref["persistent_bytes"])
            max_gap = max(max_gap, *(abs(row[field] - ref[field]) for field in compared))
    if max_gap > 1e-5:
        raise AssertionError(f"CPU and accelerator M4 means differ by {max_gap:g}.")
    return {
        "packed_counts_equal": True, "hidden_support_counts_equal": True,
        "max_abs_m4_mean_mse_difference": max_gap,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--seed-count", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.seed_count < 2 or args.batch_size < 1:
        parser.error("Use at least two seeds and a positive batch size.")
    device = resolve_device(args.device)
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    if device.type == "mps" and fallback != "0":
        parser.error("Set PYTORCH_ENABLE_MPS_FALLBACK=0 for a strict MPS run.")

    seeds = range(16000, 16000 + args.seed_count)
    start = perf_counter()
    packed = run_packed_capacity(device)
    hidden_support = run_hidden_support_capacity(device)
    benchmark = run_m4(device, seeds, args.batch_size)
    result = {
        "meta": {
            "device": str(device), "torch": torch.__version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "mps_cpu_fallback": fallback if device.type == "mps" else None,
            "runtime_seconds_before_cpu_reference": perf_counter() - start,
        },
        "packed_capacity": packed,
        "packed_hidden_support": hidden_support,
        "m4": benchmark,
    }
    if args.verify_cpu and device.type != "cpu":
        result["cpu_reference"] = _verify_cpu(packed, hidden_support, benchmark, seeds, args.batch_size)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Memory power experiments on {device} → {args.output}")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
