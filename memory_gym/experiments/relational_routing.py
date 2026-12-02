"""Isolate retained relations from reasoning rounds on a late-anchor XOR task."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from memory_gym.device import resolve_device, synchronize
from memory_gym.operators.parity_union_find import build_parity_union_find
from memory_gym.tasks.relational_routing import generate_relational_routing

SEED_START = 63000
CHAINS = 4
CHAIN_SIZES = (16, 64)
QUERIES_PER_DISTANCE = 8


def path_retention_probability(edges: int, kept: int, distance: int) -> float:
    """Probability all distance path edges survive a uniform subset of records."""
    if not 0 <= kept <= edges or not 0 <= distance <= edges:
        raise ValueError("Expected a subset and path no longer than the source edge list.")
    if kept < distance:
        return 0.0
    return math.prod((kept - j) / (edges - j) for j in range(distance))


def _directed(records):
    left, right, parity = records.unbind(-1)
    source = torch.cat((left, right), dim=-1).long()
    destination = torch.cat((right, left), dim=-1).long()
    sign = 1.0 - 2.0 * torch.cat((parity, parity), dim=-1).float()
    return source, destination, sign


def local_messages(records, num_nodes, anchor, anchor_value, target, rounds):
    """Propagate an anchor by one retained edge per synchronous round."""
    source, destination, signs = _directed(records)
    batch, queries = anchor.shape
    sources = source[:, None].expand(-1, queries, -1)
    destinations = destination[:, None].expand(-1, queries, -1)
    values = torch.zeros((batch, queries, num_nodes), dtype=torch.float32, device=records.device)
    values.scatter_(2, anchor.unsqueeze(-1), (1.0 - 2.0 * anchor_value.float()).unsqueeze(-1))
    out = {}
    for step in range(max(rounds) + 1):
        if step in rounds:
            out[step] = values.gather(2, target.unsqueeze(-1)).squeeze(-1)
        if step < max(rounds):
            messages = values.gather(2, sources) * signs[:, None]
            propagated = torch.zeros_like(values).scatter_add_(2, destinations, messages)
            values = (values + propagated).sign()
    return out


def shortcut_messages(records, num_nodes, anchor, anchor_value, target, rounds):
    """Compile successively longer signed shortcuts in temporary read workspace."""
    source, destination, signs = _directed(records)
    batch = records.shape[0]
    closure = torch.eye(num_nodes, device=records.device, dtype=torch.float32).expand(batch, -1, -1).clone()
    closure.view(batch, -1).scatter_(1, source * num_nodes + destination, signs)
    rows = torch.arange(batch, device=records.device)[:, None]
    anchor_sign = 1.0 - 2.0 * anchor_value.float()
    out = {}
    for step in range(max(rounds) + 1):
        if step in rounds:
            out[step] = closure[rows, anchor, target] * anchor_sign
        if step < max(rounds):
            closure = (closure @ closure).sign()
    return out


def _measure_forked(signals, truth, distances, queries_per_distance):
    """Use a default zero bit on unknown paths and score opposite late anchors."""
    first, second = signals.chunk(2, dim=-1)
    known = first != 0
    if not torch.equal(second, -first):
        raise AssertionError("Opposite anchors must flip exactly the accessible outputs.")
    hits = (first < 0) == truth.bool()
    forked_hits = (second < 0) == (~truth.bool())
    known = known.reshape(-1, len(distances), queries_per_distance)
    hits = (hits.int() + forked_hits.int()).reshape_as(known)
    correct = hits.sum(dim=(0, 2))
    coverage = known.sum(dim=(0, 2))
    expected = truth.shape[0] * queries_per_distance + coverage
    if not torch.equal(correct, expected):
        raise AssertionError("The retained relations yielded an incorrect accessible prediction.")
    return torch.stack((coverage, correct)).cpu().numpy()


def _operator_counts(edges, num_nodes, rounds, queries, *, local):
    if local:
        return {"directed_messages_per_history_at_reported_depth": 2 * edges * rounds * queries}
    return {"dense_matrix_scalar_multiplications_per_history": num_nodes ** 3 * rounds}


@torch.inference_mode()
def run_relational_routing(device: torch.device, *, seed_count: int, batch_size: int) -> dict:
    if seed_count < 1 or batch_size < 1:
        raise ValueError("Use a positive seed count and batch size.")
    worlds = []
    for chain_nodes in CHAIN_SIZES:
        depths = (0, 1, 2, 4, 8) if chain_nodes == 16 else (0, 1, 2, 4, 8, 16, 32)
        distances = depths[1:]
        shortcut_depths = tuple(range(len(distances)))
        num_edges = CHAINS * (chain_nodes - 1)
        retentions = (num_edges, num_edges // 2)
        totals = {}
        bytes_by_method = {}
        scalar_global_hits = 0
        scalar_path_hits = 0
        scalar_bytes = 0
        for seed in range(SEED_START, SEED_START + seed_count):
            episode = generate_relational_routing(
                seed, batch_size, chain_nodes=chain_nodes, chains=CHAINS, distances=distances,
                queries_per_distance=QUERIES_PER_DISTANCE,
            ).to(device)
            anchors = episode.anchor.repeat(1, 2)
            targets = episode.target.repeat(1, 2)
            anchor_values = torch.cat((episode.anchor_value, 1 - episode.anchor_value), dim=-1)
            truth = episode.target_value
            scalar = torch.zeros(batch_size, dtype=torch.uint8, device=device)
            for parity in episode.edges[..., 2].unbind(1):
                scalar = scalar ^ parity
            scalar_global_hits += int((scalar == episode.total_edge_parity).sum().item())
            scalar_path_hits += int(((scalar[:, None] ^ episode.anchor_value) == truth).sum().item())
            scalar_bytes = scalar.untyped_storage().nbytes() // batch_size
            for kept in retentions:
                # A shuffled prefix order independent of labels makes the final FIFO suffix uniform.
                records = episode.edges[:, -kept:].clone(memory_format=torch.contiguous_format)
                raw_bytes = records.untyped_storage().nbytes() // batch_size
                if raw_bytes != 3 * kept:
                    raise AssertionError("FIFO state must own exactly three bytes per retained write.")
                local = local_messages(records, episode.num_nodes, anchors, anchor_values, targets, depths)
                shortcut = shortcut_messages(
                    records, episode.num_nodes, anchors, anchor_values, targets, shortcut_depths,
                )
                # Both readers use the same parity composition. Equal path horizons
                # must match for every query, including missing-edge paths.
                for squarings in shortcut_depths:
                    if not torch.equal(shortcut[squarings], local[2 ** squarings]):
                        raise AssertionError("Local and shortcut reach disagree at equal hop limits.")

                index = build_parity_union_find(records, episode.num_nodes)
                prediction, known = index.read(anchors, anchor_values, targets)
                compiled = (1.0 - 2.0 * prediction.to(device).float()) * known.to(device)
                if not torch.equal(compiled, local[depths[-1]]):
                    raise AssertionError("Symbolic online solver disagrees with unlimited path reach.")
                for method, cutoffs, observations, stored_bytes in (
                    ("one_edge_per_round", depths, local, raw_bytes),
                    ("dense_shortcut_squaring", shortcut_depths, shortcut, raw_bytes),
                    ("compiled_parity_union_find", (0,), {0: compiled}, index.bytes_per_history()),
                ):
                    bytes_by_method[kept, method] = stored_bytes
                    for step in cutoffs:
                        key = kept, method, step
                        observed = _measure_forked(observations[step], truth, distances, QUERIES_PER_DISTANCE)
                        totals[key] = totals.get(key, 0) + observed

        histories = seed_count * batch_size
        queries = histories * QUERIES_PER_DISTANCE
        rows = []
        for (kept, method, step), counts in totals.items():
            stored_bytes = bytes_by_method[kept, method]
            hop_limit = step if method == "one_edge_per_round" else 2 ** step
            if method == "compiled_parity_union_find":
                hop_limit = chain_nodes - 1
            for i, distance in enumerate(distances):
                known_count, correct_count = (int(v) for v in counts[:, i])
                predicted = path_retention_probability(num_edges, kept, distance) if distance <= hop_limit else 0.0
                if predicted == 0.0 and known_count != 0:
                    raise AssertionError("One-edge locality or missing-path control failed.")
                if predicted == 1.0 and known_count != queries:
                    raise AssertionError("A complete reachable path must give a correct answer.")
                rows.append({
                    "method": method,
                    "retained_input_edges": kept,
                    "input_record_retention_fraction": kept / num_edges,
                    "persistent_bytes_per_history": stored_bytes,
                    "persistent_to_raw_ratio": stored_bytes / (3 * num_edges),
                    "reasoning_rounds": step,
                    "reachable_hop_limit": hop_limit,
                    "query_distance": distance,
                    "known_count": known_count,
                    "known_fraction": known_count / queries,
                    "analytic_known_fraction": predicted,
                    "paired_anchor_accuracy": correct_count / (2 * queries),
                    "analytic_paired_anchor_accuracy": 0.5 + 0.5 * predicted,
                    "resource_counts": (
                        _operator_counts(kept, CHAINS * chain_nodes, step,
                                         len(distances) * QUERIES_PER_DISTANCE,
                                         local=method == "one_edge_per_round")
                        if method != "compiled_parity_union_find" else {"logical_constraint_updates_per_history": kept}
                    ),
                })
        worlds.append({
            "chain_nodes": chain_nodes,
            "nodes": CHAINS * chain_nodes,
            "histories": histories,
            "raw_history_bytes_per_history": 3 * num_edges,
            "paired_anchor_trials_per_distance": 2 * queries,
            "scalar_full_edge_xor_accuracy": scalar_global_hits / histories,
            "scalar_local_path_accuracy": scalar_path_hits / (queries * len(distances)),
            "scalar_persistent_bytes_per_history": scalar_bytes,
            "global_xor_analytic_local_path_accuracy": 0.5,
            "rows": rows,
        })
    return {
        "seed_start": SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "chains": CHAINS,
        "queries_per_distance": QUERIES_PER_DISTANCE,
        "compiled_solver_backend": "cpu",
        "resource_scope": "Persistent tensor payload; propagation workspace, dense closure, dispatch, and temporary pointers are distinct costs.",
        "worlds": worlds,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed-count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.seed_count, args.batch_size) < 1:
        parser.error("Seed count and batch size must be positive.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study.")

    options = {"seed_count": args.seed_count, "batch_size": args.batch_size}
    start = perf_counter()
    output = run_relational_routing(device, **options)
    synchronize(device)
    output["meta"] = {
        "device": str(device), "torch": torch.__version__,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "mps_cpu_fallback": "0" if device.type == "mps" else None,
        "runtime_seconds_before_cpu_reference": perf_counter() - start,
    }
    if args.verify_cpu and device.type != "cpu":
        reference = run_relational_routing(torch.device("cpu"), **options)
        accelerator = {k: v for k, v in output.items() if k != "meta"}
        if accelerator != reference:
            raise AssertionError("CPU and accelerator differed in exact classifications or storage counts.")
        output["cpu_reference"] = {"integer_counts_and_payloads_equal": True}
    encoded = json.dumps(output, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Relational routing on {device} → {args.output}")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
