"""Ablate discrete state resets in late-anchor parity composition."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from memory_gym.device import resolve_device
from memory_gym.experiments.learned_routing import (
    EVAL_SEED,
    QUERIES_PER_DISTANCE,
    MessageCell,
    _fit_truth_table,
    _trace,
)
from memory_gym.tasks.learned_relations import generate_learned_relations

DISTANCES = (1, 4, 8, 16, 24, 32, 48)
TRAIN_LENGTH = 6
TRAIN_STEPS = 200


def _train_unrolled(cell, device):
    ids = torch.arange(1 << TRAIN_LENGTH, device=device).int()
    sequences = ((ids[:, None] >> torch.arange(TRAIN_LENGTH, device=device).int()) & 1)
    targets = (sequences.cumsum(1, dtype=torch.int32) % 2).float()
    optimizer = torch.optim.Adam(cell.parameters(), lr=0.005)
    for _ in range(TRAIN_STEPS):
        state = torch.zeros_like(targets[:, 0])
        logits = []
        for edge in sequences.unbind(1):
            value = cell(state, edge)
            logits.append(value)
            state = value.sigmoid()
        # Each horizon sees every possible sequence uniformly. No teacher forcing.
        loss = F.binary_cross_entropy_with_logits(torch.stack(logits, dim=1), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate(device, frozen, unrolled, seed_count, batch_size):
    methods = (("hard", frozen, False), ("soft_frozen", frozen, True), ("soft_unrolled", unrolled, True))
    options = [(topology, retention, route) for topology in ("chain", "random")
               for retention in (1.0, 0.5) for route in ("local", "longest_valid")]
    aggregates = {(topology, retention, route, name): torch.zeros((len(DISTANCES), 5), dtype=torch.float64)
                  for topology, retention, route in options for name, _, _ in methods}
    read_count = seed_count * batch_size * QUERIES_PER_DISTANCE
    for topology, retention, route in options:
        for seed in range(EVAL_SEED, EVAL_SEED + seed_count):
            episode = generate_learned_relations(
                seed, batch_size, topology=topology, num_nodes=128, distances=DISTANCES,
                queries_per_distance=QUERIES_PER_DISTANCE, retention=retention,
            ).to(device)
            reference = (episode.target_value ^ episode.anchor_value).float()
            steps = max(DISTANCES)
            for method, cell, continuous in methods:
                message, reached, contacts, traffic, _ = _trace(
                    episode, route, None, cell, {steps}, continuous=continuous,
                )[steps]
                if not torch.equal(reached, episode.path_intact):
                    raise AssertionError("The chosen contact limit must cover every intact path.")
                incorrect = ((message > 0.5) != reference.bool()) & reached
                if method == "hard" and incorrect.any():
                    raise AssertionError("Hard parity reference made a composition error.")
                brier = (message.float() - reference).square() * reached
                values = torch.stack((reached, incorrect, brier, contacts, traffic), -1)
                summary = values.reshape(batch_size, len(DISTANCES), QUERIES_PER_DISTANCE, 5).sum((0, 2))
                aggregates[topology, retention, route, method] += summary.cpu().double()

    rows = []
    for (topology, retention, route, method), totals in aggregates.items():
        for distance, (reached, incorrect, brier, contacts, traffic) in zip(DISTANCES, totals.tolist(), strict=True):
            rows.append({
                "topology": topology, "retention": retention, "route": route, "message": method,
                "distance": distance, "queries": read_count, "reached": int(reached),
                "composition_errors": int(incorrect),
                "reach_only_paired_accuracy_ceiling": 0.5 + reached / (2 * read_count),
                "paired_accuracy": 0.5 + reached / (2 * read_count) - incorrect / read_count,
                "brier_given_reach": brier / reached if reached else None,
                "mean_contacts": contacts / read_count, "mean_logical_read_bytes": traffic / read_count,
            })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed-count", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--initialization-seed", type=int, default=324)
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.seed_count, args.batch_size) < 1:
        parser.error("Seed count and batch size must be positive.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study.")
    torch.manual_seed(args.initialization_seed)
    frozen = MessageCell().to(device).eval()
    _fit_truth_table(frozen, device)
    unrolled = deepcopy(frozen)
    _train_unrolled(unrolled, device)
    rows = evaluate(device, frozen, unrolled, args.seed_count, args.batch_size)
    output = {
        "meta": {
            "device": str(device), "torch": torch.__version__, "seed_count": args.seed_count,
            "batch_size": args.batch_size, "initialization_seed": args.initialization_seed,
            "evaluation_seed_start": EVAL_SEED,
            "mps_cpu_fallback": "0" if device.type == "mps" else None,
        },
        "training": {
            "max_unrolled_contacts": TRAIN_LENGTH, "unrolled_steps": TRAIN_STEPS,
            "trainable_parameters_per_cell": sum(p.numel() for p in frozen.parameters()),
        },
        "rows": rows,
    }
    if args.verify_cpu and device.type != "cpu":
        reference = evaluate(torch.device("cpu"), frozen.cpu(), unrolled.cpu(), args.seed_count, args.batch_size)
        brier_gap = 0.0
        for current, expected in zip(rows, reference, strict=True):
            if current["brier_given_reach"] is not None:
                brier_gap = max(brier_gap, abs(current["brier_given_reach"] - expected["brier_given_reach"]))
            if any(current[key] != expected[key] for key in current if key != "brier_given_reach"):
                raise AssertionError("CPU and accelerator composition counts differ.")
        if brier_gap > 1e-5:
            raise AssertionError(f"CPU and accelerator Brier scores differ by {brier_gap}.")
        output["cpu_reference"] = {"counts_equal": True, "max_brier_gap": brier_gap}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Continuous routing on {device} → {args.output}")


if __name__ == "__main__":
    main()
