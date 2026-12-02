"""Rooted parity relations with one fact store shared by all competing readers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import torch

from memory_gym.tasks.generators import _make_generator

JUMP_LENGTHS = (1, 2, 4, 8)
TOPOLOGIES = ("chain", "binary", "ternary", "random")


@dataclass(frozen=True)
class LearnedRelations:
    """The reader sees the three fact tensors and the anchor/target query."""

    jump_targets: torch.Tensor
    jump_parities: torch.Tensor
    depth: torch.Tensor
    anchor: torch.Tensor
    anchor_value: torch.Tensor
    target: torch.Tensor
    target_value: torch.Tensor
    path_intact: torch.Tensor

    def to(self, device: torch.device | str) -> LearnedRelations:
        return LearnedRelations(
            jump_targets=self.jump_targets.to(device),
            jump_parities=self.jump_parities.to(device),
            depth=self.depth.to(device),
            anchor=self.anchor.to(device),
            anchor_value=self.anchor_value.to(device),
            target=self.target.to(device),
            target_value=self.target_value.to(device),
            path_intact=self.path_intact.to(device),
        )

    def bytes_per_history(self) -> int:
        """Count physically allocated fact tensors, excluding incoming queries and scoring."""
        buffers = (
            self.jump_targets.untyped_storage(),
            self.jump_parities.untyped_storage(),
            self.depth.untyped_storage(),
        )
        return sum(buffer.nbytes() for buffer in buffers) // self.jump_targets.shape[0]


def _tree_parents(topology, batch_size, num_nodes, generator):
    nodes = torch.arange(num_nodes, device="cpu")
    if topology == "chain":
        return (nodes - 1).expand(batch_size, -1)
    if topology == "binary":
        return ((nodes - 1) // 2).expand(batch_size, -1)
    if topology == "ternary":
        return ((nodes - 1) // 3).expand(batch_size, -1)

    # A fixed-depth backbone makes held-out longer distances feasible. Spurs
    # then choose a parent uniformly from the preceding vertices.
    backbone = max(1, num_nodes // 2)
    spine = (nodes[:backbone] - 1).expand(batch_size, -1)
    spurs = torch.stack([
        torch.randint(node, (batch_size,), generator=generator, device="cpu")
        for node in range(backbone, num_nodes)
    ], dim=1)
    return torch.cat((spine, spurs), dim=1)


def _jump_table(parent, levels):
    targets = [parent]
    for _ in range(1, levels):
        previous = targets[-1]
        next_target = previous.gather(1, previous.clamp_min(0))
        targets.append(torch.where(previous >= 0, next_target, -1))
    return targets


def _stored_parities(retained_jumps, edge_parities):
    parity = torch.where(retained_jumps[0] >= 0, edge_parities, 0)
    parities = [parity]
    for level, targets in enumerate(retained_jumps[1:], start=1):
        midpoint = retained_jumps[level - 1].clamp_min(0)
        parity = torch.where(targets >= 0, parity ^ parity.gather(1, midpoint), 0)
        parities.append(parity)
    return torch.stack(parities, dim=-1)


def _node_depths(jumps):
    location = torch.arange(jumps[0].shape[1], device="cpu").expand_as(jumps[0])
    depth = torch.zeros_like(location)
    for level in range(len(jumps) - 1, -1, -1):
        endpoint = jumps[level].gather(1, location)
        can_jump = endpoint >= 0
        depth = depth + can_jump * (1 << level)
        location = torch.where(can_jump, endpoint, location)
    return depth


def _ascend(start, distance, jumps):
    location = start
    for level in range(distance.bit_length()):
        if distance & (1 << level):
            endpoint = jumps[level].gather(1, location.clamp_min(0))
            location = torch.where(location >= 0, endpoint, -1)
    return location


def generate_learned_relations(
    seed: int,
    batch_size: int,
    *,
    topology: str,
    num_nodes: int,
    distances: Sequence[int],
    queries_per_distance: int,
    retention: float = 1.0,
) -> LearnedRelations:
    """Generate CPU-seeded trees, compile observed relations, and sample late queries.

    Logical vertices have iid fair bits. Each parent edge reveals the XOR of
    its endpoints, which gives independent fair edge labels and a separate
    fair root bit. A query reveals an ancestor's bit and asks for a descendant's
    bit. Physical vertex IDs are randomly permuted per history. For each
    requested distance, sample descendants uniformly with replacement from
    vertices that have an ancestor that far away. Query columns follow the
    given distance order, without an extra distance channel.

    The writer retains exactly round((num_nodes - 1) * retention) edges per
    history. Doubling composes only retained edges and omits any shortcut that
    crosses a discarded edge. Depths describe the original tree and carry
    no label bits. Conditioned on the store and the anchor bit, the target is
    fair if its path to the anchor contains any missing edge. Each query is
    answered independently, so other queries' anchor bits are unavailable.
    """
    distances = tuple(distances)
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be one of {TOPOLOGIES}.")
    if not 2 <= num_nodes <= 256 or batch_size < 1 or queries_per_distance < 1:
        raise ValueError("Expected 2–256 vertices and positive batch and query counts.")
    if not distances or any(not isinstance(distance, int) or not 1 <= distance < num_nodes
                            for distance in distances):
        raise ValueError("Provide one or more positive integer distances below num_nodes.")
    if not isfinite(retention) or not 0.0 <= retention <= 1.0:
        raise ValueError("retention must be in [0, 1].")

    generator = _make_generator(seed)
    parents = _tree_parents(topology, batch_size, num_nodes, generator)
    levels = max(len(JUMP_LENGTHS), (num_nodes - 1).bit_length())
    full_jumps = _jump_table(parents, levels)
    depths = _node_depths(full_jumps)
    node_bits = torch.randint(2, (batch_size, num_nodes), dtype=torch.uint8,
                              generator=generator, device="cpu")
    edge_parities = node_bits ^ node_bits.gather(1, parents.clamp_min(0))

    edge_order = torch.stack([
        torch.randperm(num_nodes - 1, generator=generator, device="cpu")
        for _ in range(batch_size)
    ])
    retained_count = round((num_nodes - 1) * retention)
    retained = torch.zeros_like(parents, dtype=torch.bool)
    retained.scatter_(1, 1 + edge_order[:, :retained_count], True)
    retained_jumps = _jump_table(torch.where(retained, parents, -1), levels)

    labels = torch.stack([
        torch.randperm(num_nodes, generator=generator, device="cpu")
        for _ in range(batch_size)
    ])
    order = labels.argsort(dim=1)
    slots = len(JUMP_LENGTHS)
    logical_targets = torch.stack(retained_jumps[:slots], dim=-1)
    physical_targets = labels.gather(1, logical_targets.flatten(1).clamp_min(0)).reshape_as(logical_targets)
    physical_targets = torch.where(logical_targets >= 0, physical_targets, -1)
    fact_order = order.unsqueeze(-1).expand(-1, -1, slots)
    jump_targets = physical_targets.gather(1, fact_order).to(torch.int16)
    jump_parities = _stored_parities(retained_jumps[:slots], edge_parities).gather(1, fact_order)
    depth = depths.gather(1, order).to(torch.int16)

    anchors, descendants, intact = [], [], []
    for distance in distances:
        candidates = depths >= distance
        if not candidates.any(dim=1).all():
            raise ValueError(f"Some {topology} trees with {num_nodes} vertices cannot span distance {distance}.")
        start = torch.multinomial(candidates.float(), queries_per_distance, replacement=True,
                                  generator=generator)
        descendants.append(start)
        anchors.append(_ascend(start, distance, full_jumps))
        intact.append(_ascend(start, distance, retained_jumps) >= 0)

    logical_anchor = torch.cat(anchors, dim=1)
    logical_target = torch.cat(descendants, dim=1)
    return LearnedRelations(
        jump_targets=jump_targets,
        jump_parities=jump_parities,
        depth=depth,
        anchor=labels.gather(1, logical_anchor),
        anchor_value=node_bits.gather(1, logical_anchor),
        target=labels.gather(1, logical_target),
        target_value=node_bits.gather(1, logical_target),
        path_intact=torch.cat(intact, dim=1),
    )
