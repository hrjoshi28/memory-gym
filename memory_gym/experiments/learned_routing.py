"""Learn to schedule contacts in a shared compiled relation bank."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from memory_gym.device import resolve_device, synchronize
from memory_gym.operators.parity_union_find import build_parity_union_find
from memory_gym.tasks.learned_relations import (
    JUMP_LENGTHS,
    LearnedRelations,
    generate_learned_relations,
)

POLICIES = ("local", "learned", "longest_valid")
BUDGETS = (("contacts", 2), ("contacts", 4), ("contacts", 8),
           ("logical_bytes", 22), ("logical_bytes", 58), ("logical_bytes", 94))
EVAL_WORLDS = (
    ("chain", 128, (1, 4, 8, 16, 24, 32, 48)),
    ("ternary", 128, (1, 2, 3, 4)),
    ("random", 128, (1, 4, 8, 16, 24, 32, 48)),
)
TRAIN_SEED = 72401
EVAL_SEED = 73000
TRAIN_BATCHES = 16
QUERIES_PER_DISTANCE = 8
HIDDEN = 12


class MessageCell(nn.Module):
    """A shared learned transform for an accumulated bit and an edge bit."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))

    def forward(self, running, edge):
        return self.layers(torch.stack((running, edge), dim=-1).float()).squeeze(-1)


class JumpRouter(nn.Module):
    """Score public jump lengths against the remaining depth gap."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(3, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))

    def forward(self, gaps, lengths):
        lengths = lengths.expand(gaps.shape[0], -1).float()
        gap = gaps[:, None].expand_as(lengths).float()
        x = torch.stack((lengths / 8, lengths / gap.clamp_min(1),
                         (gap - lengths) / (gap + lengths)), dim=-1)
        return self.layers(x).squeeze(-1)


def _training_choices(device):
    gaps, legal, labels = [], [], []
    lengths = torch.tensor(JUMP_LENGTHS, device=device)
    for i in range(TRAIN_BATCHES):
        name, nodes, distances = (
            ("chain", 24, tuple(range(1, 14))) if i % 2 == 0
            else ("binary", 63, (1, 2, 3, 4, 5))
        )
        episode = generate_learned_relations(
            TRAIN_SEED + i, 32, topology=name, num_nodes=nodes, distances=distances,
            queries_per_distance=QUERIES_PER_DISTANCE, retention=1.0 if i % 4 < 2 else 0.8,
        ).to(device)
        rows = torch.arange(len(episode.depth), device=device)[:, None]
        remaining = episode.depth[rows, episode.target] - episode.depth[rows, episode.anchor]
        available = episode.jump_targets[rows, episode.target] >= 0
        choices = available & (lengths <= remaining.unsqueeze(-1))
        usable = choices.any(-1)
        gaps.append(remaining[usable].long())
        legal.append(choices[usable])
        labels.append((choices * lengths).argmax(-1)[usable])
    return torch.cat(gaps), torch.cat(legal), torch.cat(labels)


def _fit_truth_table(cell, device):
    running = torch.tensor((0, 0, 1, 1), device=device)
    edge = torch.tensor((0, 1, 0, 1), device=device)
    labels = (running ^ edge).float()
    optimizer = torch.optim.Adam(cell.parameters(), lr=0.04)
    for _ in range(160):
        cell_loss = F.binary_cross_entropy_with_logits(cell(running, edge), labels)
        optimizer.zero_grad(set_to_none=True)
        cell_loss.backward()
        optimizer.step()
    with torch.no_grad():
        truth_table = (cell(running, edge) > 0).long()
        if not torch.equal(truth_table, labels.long()):
            raise AssertionError("The shared learned message cell failed its binary truth table.")
    return truth_table


def train(device, *, initialization_seed):
    torch.manual_seed(initialization_seed)
    router = JumpRouter().to(device)
    cell = MessageCell().to(device)
    lengths = torch.tensor(JUMP_LENGTHS, device=device)
    gaps, legal, target = _training_choices(device)

    optimizer = torch.optim.Adam(router.parameters(), lr=0.012)
    shuffle = torch.Generator().manual_seed(initialization_seed + 1)
    for _ in range(14):
        for index in torch.randperm(len(gaps), generator=shuffle).split(512):
            index = index.to(device)
            scores = router(gaps[index], lengths).masked_fill(~legal[index], -torch.inf)
            router_loss = F.cross_entropy(scores, target[index])
            optimizer.zero_grad(set_to_none=True)
            router_loss.backward()
            optimizer.step()

    truth_table = _fit_truth_table(cell, device)
    with torch.no_grad():
        train_accuracy = (router(gaps, lengths).masked_fill(~legal, -torch.inf).argmax(-1) == target).float().mean()
    return router.eval(), cell.eval(), {
        "initialization_seed": initialization_seed,
        "training_histories": 32 * TRAIN_BATCHES,
        "router_training_examples": len(gaps),
        "router_training_action_accuracy": train_accuracy.item(),
        "shared_message_cell_truth_table": truth_table.tolist(),
        "router_parameters": sum(p.numel() for p in router.parameters()),
        "router_parameter_bytes": sum(p.numel() * p.element_size() for p in router.parameters()),
        "shared_message_cell_parameters": sum(p.numel() for p in cell.parameters()),
        "shared_message_cell_parameter_bytes": sum(p.numel() * p.element_size() for p in cell.parameters()),
        "training_topologies": ["chain", "binary"],
        "routing_labels": "Largest available admissible dyadic jump from the frozen bank.",
    }


def _costs(episode, policy):
    metadata = episode.jump_targets.element_size() * (1 if policy == "local" else len(JUMP_LENGTHS))
    parity = episode.jump_parities.element_size()
    depths = 2 * episode.depth.element_size()
    return depths, metadata, parity


def _step_limit(episode, policy, kind, budget):
    if kind == "contacts":
        return budget
    depths, metadata, parity = _costs(episode, policy)
    return max(0, (budget - depths) // (metadata + parity))


@torch.no_grad()
def _trace(episode, policy, router, cell, checkpoints, *, continuous=False):
    """Record budget cutoffs along one trajectory with no anchor-bit input."""
    device = episode.jump_targets.device
    position = episode.target.clone()
    rows = torch.arange(len(position), device=device)[:, None]
    lengths = torch.tensor(JUMP_LENGTHS, device=device)
    delta = episode.depth[rows, position].long() - episode.depth[rows, episode.anchor].long()
    accumulator = torch.zeros_like(position, dtype=torch.float32 if continuous else position.dtype)
    depths, metadata, parity_width = _costs(episode, policy)
    alive = torch.ones_like(position, dtype=torch.bool)
    contacts = torch.zeros_like(position)
    attempts = torch.zeros_like(position)
    states = {}
    maximum = max(checkpoints)

    for step in range(maximum + 1):
        if step in checkpoints:
            known = alive & (position == episode.anchor)
            logical_bytes = depths + attempts * metadata + contacts * parity_width
            states[step] = (accumulator, known, contacts.clone(), logical_bytes, attempts.clone())
        if step == maximum:
            break
        active = alive & (delta > 0)
        attempts += active
        if policy == "local":
            destination = episode.jump_targets[rows, position, 0].long()
            hop = torch.ones_like(position)
            parity = episode.jump_parities[rows, position, 0]
        else:
            options = episode.jump_targets[rows, position]
            legal = (options >= 0) & (lengths <= delta.unsqueeze(-1))
            if policy == "learned":
                scores = router(delta.flatten(), lengths).reshape_as(legal)
                scores = scores.masked_fill(~legal, -torch.inf)
            else:
                scores = lengths.expand_as(legal).masked_fill(~legal, -1)
            choice = scores.argmax(-1)
            destination = options.gather(-1, choice.unsqueeze(-1)).squeeze(-1).long()
            destination = torch.where(legal.any(-1), destination, -1)
            hop = lengths[choice]
            parity = episode.jump_parities[rows, position, choice]
        advanced = active & (destination >= 0)
        alive = alive & (~active | advanced)
        logits = cell(accumulator, parity)
        message = logits.sigmoid() if continuous else (logits > 0).long()
        accumulator = torch.where(advanced, message, accumulator)
        position = torch.where(advanced, destination, position)
        delta = torch.where(advanced, delta - hop, delta)
        contacts += advanced
    return states


def _apply_anchor(relative, known, anchor_value):
    return torch.where(known, relative ^ anchor_value.long(), 0)


def _measure(episode, snapshot, mode, budget):
    relative, known, contacts, data_bytes, attempts = snapshot
    if mode == "logical_bytes" and (data_bytes > budget).any():
        raise AssertionError("Reader exceeded its logical metadata and payload budget.")
    if (known & ~episode.path_intact).any():
        raise AssertionError("An answer crossed an unavailable path.")
    pred = _apply_anchor(relative, known, episode.anchor_value)
    flipped = _apply_anchor(relative, known, 1 - episode.anchor_value)
    if not torch.equal(pred ^ known.long(), flipped):
        raise AssertionError("The paired late anchors exposed a noncompositional answer.")
    truth = episode.target_value
    correct = (pred == truth).long() + (flipped == (1 - truth)).long()
    if not torch.equal(correct, 1 + known.long()):
        raise AssertionError("The shared message cell made a composition error.")
    outcome = (correct, known, episode.path_intact)
    if contacts is not None:
        outcome += (contacts, data_bytes, attempts)
    return torch.stack(outcome, dim=-1)


def _trap_episode(device):
    # Two identical first contact lists. Only one of the two candidate
    # destinations has a shortcut that completes the query in the next step.
    n = 11
    targets = torch.full((2, n, len(JUMP_LENGTHS)), -1, dtype=torch.int16)
    targets[:, 1:, 0] = torch.arange(n - 1)
    targets[:, 10, 1] = 8
    targets[:, 10, 3] = 2
    targets[0, 2, 1] = 0
    targets[1, 8, 3] = 0
    # Exhaust every relative assignment in each shortcut geometry. This
    # prevents success from memorizing a constant truth for the fixture.
    histories = 1 << (n - 1)
    relative_bits = ((torch.arange(histories)[:, None] >> torch.arange(n - 1)) & 1).to(torch.uint8)
    bits = F.pad(relative_bits, (1, 0)).repeat(2, 1)
    targets = targets.repeat_interleave(histories, dim=0)
    endpoint_bits = bits.gather(1, targets.long().clamp_min(0).flatten(1)).reshape_as(targets)
    parity = (bits[:, :, None] ^ endpoint_bits).masked_fill(targets < 0, 0)
    batch = len(bits)
    anchor = torch.zeros((batch, 1), dtype=torch.long)
    target = torch.full((batch, 1), n - 1, dtype=torch.long)
    return LearnedRelations(
        targets, parity, torch.arange(n, dtype=torch.int16).expand(batch, -1).clone(),
        anchor, bits.gather(1, anchor), target, bits.gather(1, target),
        torch.ones_like(anchor, dtype=torch.bool),
    ).to(device)


@torch.no_grad()
def _paired_trap(device, router, cell):
    episode = _trap_episode(device)
    batch = len(episode.depth)
    rows = torch.arange(batch, device=device)
    first = episode.jump_targets[rows, episode.target[:, 0]].long()
    second = episode.jump_targets[rows[:, None], first.clamp_min(0)].long()
    feasible = (second == episode.anchor[:, :, None]) & (first >= 0).unsqueeze(-1)
    if not torch.equal(feasible.any(-1).sum(-1), torch.ones(batch, device=device, dtype=torch.long)):
        raise AssertionError("The lookahead witness needs one viable first contact per world.")
    first_slot = feasible.any(-1).long().argmax(-1)
    intermediate = first[rows, first_slot]
    second_slot = feasible[rows, first_slot].long().argmax(-1)
    bits = episode.jump_parities[rows, episode.target[:, 0], first_slot].long()
    bits = (cell(torch.zeros_like(bits), bits) > 0).long()
    relative = (cell(bits, episode.jump_parities[rows, intermediate, second_slot]) > 0).long()[:, None]
    known = torch.ones_like(relative, dtype=torch.bool)
    depths, metadata, payload = _costs(episode, "learned")
    candidates = (first >= 0).sum(-1, keepdim=True)
    probes = depths + (1 + candidates) * metadata + 2 * payload
    two_contact_cost = depths + 2 * (metadata + payload)
    configs = dict(
        (name, _trace(episode, name, router, cell, {2})[2]) for name in POLICIES
    )
    configs["two_step_lookahead"] = (
        relative, known, torch.full_like(relative, 2), probes, 1 + candidates,
    )
    outcomes = []
    for name, state in configs.items():
        score = _measure(episode, state, "contacts", 2)
        outcomes.append({
            "method": name,
            "paired_anchor_accuracy": score[..., 0].float().mean().item() / 2,
            "certified_fraction_by_geometry": state[1].view(2, -1).float().mean(dim=1).tolist(),
            "max_logical_read_bytes": state[3].max().item(),
        })
    return {
        "max_contacts": 2,
        "shared_store_bytes_per_history": episode.bytes_per_history(),
        "pair_first_valid_lengths": [1, 2, 8],
        "unique_successful_first_lengths": [8, 2],
        "relative_assignments_per_geometry": batch // 2,
        "store_model": "Independent compiled-shortcut erasure with all one-hop facts intact.",
        "two_contact_no_lookahead_byte_budget": two_contact_cost,
        "two_contact_path_reader_accuracy_upper_bound": 0.75,
        "rows": outcomes,
    }


def _component_parity(episode):
    """Compile one-hop retained facts and read component/offset pairs directly."""
    parents = episode.jump_targets[..., 0]
    valid = parents >= 0
    sources = torch.arange(parents.shape[1], device=parents.device).expand_as(parents)
    records = torch.stack((sources, parents, episode.jump_parities[..., 0]), dim=-1)
    records = records[valid].reshape(len(parents), -1, 3).to(torch.uint8)
    index = build_parity_union_find(records, parents.shape[1])
    relative, known = index.read(episode.anchor, torch.zeros_like(episode.anchor_value), episode.target)
    if not torch.equal(known, episode.path_intact):
        raise AssertionError("Compiled component parity disagrees with the retained path.")
    return relative, known, index.bytes_per_history()


@torch.no_grad()
def evaluate(device, router, cell, *, seed_count, batch_size):
    worlds = []
    for topology, nodes, distances in EVAL_WORLDS:
        for retention in (1.0, 0.5):
            pairs = [(mode, budget, policy) for mode, budget in BUDGETS for policy in POLICIES]
            metrics = [[] for _ in pairs]
            direct_metrics = []
            for seed in range(EVAL_SEED, EVAL_SEED + seed_count):
                episode = generate_learned_relations(
                    seed, batch_size, topology=topology, num_nodes=nodes, distances=distances,
                    queries_per_distance=QUERIES_PER_DISTANCE, retention=retention,
                ).to(device)
                direct_bit, direct_known, direct_bytes = _component_parity(episode)
                direct = _measure(episode, (direct_bit.long(), direct_known, None, None, None), "direct", 0)
                direct_metrics.append(direct[..., :3].reshape(
                    -1, len(distances), QUERIES_PER_DISTANCE, 3,
                ).sum((0, 2)).cpu())
                checkpoints = {(mode, budget, policy): _step_limit(episode, policy, mode, budget)
                               for mode, budget, policy in pairs}
                traces = {p: _trace(episode, p, router, cell,
                                    {steps for key, steps in checkpoints.items() if key[2] == p})
                          for p in POLICIES}
                for i, (mode, budget, policy) in enumerate(pairs):
                    snapshot = traces[policy][checkpoints[mode, budget, policy]]
                    result = _measure(episode, snapshot, mode, budget)
                    metrics[i].append(result.reshape(-1, len(distances), QUERIES_PER_DISTANCE, 6).sum((0, 2)).cpu())

            counts = torch.stack([torch.stack(values).sum(0) for values in metrics]).numpy()
            per_seed = np.stack([torch.stack(values).numpy() for values in metrics])
            queries = seed_count * batch_size * QUERIES_PER_DISTANCE
            bootstrap = np.random.default_rng(733).integers(0, seed_count, size=(2000, seed_count))
            rows = []
            for i, (mode, budget, policy) in enumerate(pairs):
                counts_by_distance = counts[i]
                local = pairs.index((mode, budget, "local"))
                delta_seed = (per_seed[i, :, :, 0] - per_seed[local, :, :, 0]).mean(axis=1)
                greedy = pairs.index((mode, budget, "longest_valid"))
                delta_vs_greedy = (per_seed[i, :, :, 0] - per_seed[greedy, :, :, 0]).mean(axis=1)
                denominator = 2 * batch_size * QUERIES_PER_DISTANCE
                delta_samples = delta_seed[bootstrap].mean(axis=1) / denominator
                greedy_samples = delta_vs_greedy[bootstrap].mean(axis=1) / denominator
                rows.append({
                    "method": policy, "budget_kind": mode, "budget": budget,
                    "paired_accuracy": float(counts_by_distance[:, 0].mean() / (2 * queries)),
                    "accuracy_delta_vs_local_ci95": np.quantile(delta_samples, (0.025, 0.975)).tolist(),
                    "accuracy_delta_vs_longest_valid_ci95": np.quantile(greedy_samples, (0.025, 0.975)).tolist(),
                    "mean_contacts": float(counts_by_distance[:, 3].mean() / queries),
                    "mean_logical_read_bytes": float(counts_by_distance[:, 4].mean() / queries),
                    "mean_route_attempts": float(counts_by_distance[:, 5].mean() / queries),
                    "by_distance": [
                        {
                            "distance": distance,
                            "paired_accuracy": int(row[0]) / (2 * queries),
                            "answered_queries": int(row[1]),
                            "intact_queries": int(row[2]),
                            "query_count": queries,
                        }
                        for distance, row in zip(distances, counts_by_distance, strict=True)
                    ],
                })
            direct = torch.stack(direct_metrics).sum(0)
            worlds.append({                "topology": topology, "nodes": nodes, "retention": retention,
                "histories": seed_count * batch_size,
                "shared_fact_store_bytes_per_history": episode.bytes_per_history(),
                "component_parity_baseline": {
                    "backend": "cpu",
                    "persistent_bytes_per_history": direct_bytes,
                    "logical_read_bytes_per_query": 4,
                    "paired_accuracy": direct[:, 0].double().mean().item() / (2 * queries),
                    "by_distance": [
                        {"distance": distance, "paired_accuracy": int(row[0]) / (2 * queries),
                         "answered_queries": int(row[1]), "intact_queries": int(row[2]),
                         "query_count": queries}
                        for distance, row in zip(distances, direct, strict=True)
                    ],
                },
                "rows": rows,
            })
    return worlds


def run_learned_routing(device, *, seed_count, batch_size, initialization_seed, verify_cpu=False):
    start = perf_counter()
    router, cell, training = train(device, initialization_seed=initialization_seed)
    synchronize(device)
    training_seconds = perf_counter() - start
    cases = evaluate(device, router, cell, seed_count=seed_count, batch_size=batch_size)
    trap = _paired_trap(device, router, cell)
    synchronize(device)
    result = {
        "meta": {
            "device": str(device), "torch": torch.__version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "mps_cpu_fallback": "0" if device.type == "mps" else None,
            "training_seconds": training_seconds,
            "evaluation_seconds": perf_counter() - start - training_seconds,
            "seed_count": seed_count, "batch_size": batch_size,
            "evaluation_seed_start": EVAL_SEED,
        },
        "training": training,
        "accounting": {
            "router_dense_products_per_scored_candidate": 4 * HIDDEN,
            "message_dense_products_per_application": 3 * HIDDEN,
            "router_hidden_tensor_bytes_per_logical_query": 4 * HIDDEN * len(JUMP_LENGTHS),
            "message_hidden_tensor_bytes_per_logical_query": 4 * HIDDEN,
            "scope": "Logical metadata/payload bytes per query; shared parameters, compilation, temporary tensors, search arithmetic and hardware transport are separate.",
        },
        "worlds": cases,
        "paired_greedy_trap": trap,
    }
    if verify_cpu and device.type != "cpu":
        cpu = evaluate(torch.device("cpu"), router.cpu(), cell.cpu(), seed_count=seed_count, batch_size=batch_size)
        if cases != cpu or trap != _paired_trap(torch.device("cpu"), router, cell):
            raise AssertionError("Frozen accelerator models and CPU reference differ in reported read counts or results.")
        result["cpu_reference"] = {"frozen_model_and_exact_routing_counts_agree": True}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed-count", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--initialization-seed", type=int, default=324)
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.seed_count < 2 or args.batch_size < 1:
        parser.error("Use at least two seed batches with positive batch size.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study.")
    output = run_learned_routing(
        device, seed_count=args.seed_count, batch_size=args.batch_size,
        initialization_seed=args.initialization_seed, verify_cpu=args.verify_cpu,
    )
    encoded = json.dumps(output, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Learned routing on {device} → {args.output}")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
