"""A path-composition task with a late anchor label and randomized node IDs."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from memory_gym.tasks.generators import _make_generator


@dataclass(frozen=True)
class RelationalRoutingEpisode:
    """The writer sees only edges; the evaluator releases one anchor bit per query."""

    edges: torch.Tensor
    anchor: torch.Tensor
    target: torch.Tensor
    anchor_value: torch.Tensor
    target_value: torch.Tensor
    distances: tuple[int, ...]
    queries_per_distance: int
    num_nodes: int

    def to(self, device: torch.device | str) -> RelationalRoutingEpisode:
        return RelationalRoutingEpisode(
            edges=self.edges.to(device),
            anchor=self.anchor.to(device),
            target=self.target.to(device),
            anchor_value=self.anchor_value.to(device),
            target_value=self.target_value.to(device),
            distances=self.distances,
            queries_per_distance=self.queries_per_distance,
            num_nodes=self.num_nodes,
        )

    @property
    def total_edge_parity(self) -> torch.Tensor:
        return self.edges[..., 2].sum(dim=-1).remainder(2).to(torch.uint8)


def _permutations(batch_size: int, size: int, generator: torch.Generator) -> torch.Tensor:
    return torch.stack([torch.randperm(size, generator=generator) for _ in range(batch_size)])


def generate_relational_routing(
    seed: int,
    batch_size: int,
    *,
    chain_nodes: int = 16,
    chains: int = 4,
    distances: tuple[int, ...] = (1, 2, 4, 8),
    queries_per_distance: int = 16,
) -> RelationalRoutingEpisode:
    """Draw disjoint paths with fair node labels and emit only edge parities.

    A per-history permutation hides the relationship between node IDs and
    their order along each path. A separate permutation randomizes edge-write
    order. Query endpoints are sampled uniformly with replacement from all
    ordered pairs at a requested distance; the distance is evaluator metadata.
    """
    num_nodes = chains * chain_nodes
    distances = tuple(distances)
    if batch_size < 1 or queries_per_distance < 1 or chains < 1 or chain_nodes < 2:
        raise ValueError("Use positive batch, query and chain counts and at least two nodes per chain.")
    if num_nodes > 256:
        raise ValueError("Three-byte edge records support at most 256 node IDs.")
    if not distances or any(d < 1 or d >= chain_nodes for d in distances):
        raise ValueError("Every query distance must be at least one and less than a chain length.")
    if len(set(distances)) != len(distances):
        raise ValueError("Query distances must be distinct.")

    generator = _make_generator(seed)
    node_ids = _permutations(batch_size, num_nodes, generator)
    bits = torch.randint(0, 2, (batch_size, num_nodes), generator=generator, dtype=torch.uint8)
    paths = node_ids.reshape(batch_size, chains, chain_nodes)
    path_bits = bits.reshape(batch_size, chains, chain_nodes)
    parities = path_bits[..., :-1] ^ path_bits[..., 1:]
    edges = torch.stack((paths[..., :-1].to(torch.uint8), paths[..., 1:].to(torch.uint8), parities), dim=-1)
    edges = edges.reshape(batch_size, -1, 3)
    permutation = _permutations(batch_size, edges.shape[1], generator)
    edges = edges.gather(1, permutation[..., None].expand(-1, -1, 3))

    left, right = [], []
    shape = (batch_size, queries_per_distance)
    for distance in distances:
        chain_start = chain_nodes * torch.randint(chains, shape, generator=generator)
        start = chain_start + torch.randint(chain_nodes - distance, shape, generator=generator)
        end = start + distance
        reverse = torch.randint(2, shape, generator=generator, dtype=torch.bool)
        left.append(torch.where(reverse, end, start))
        right.append(torch.where(reverse, start, end))
    anchor_logical = torch.cat(left, dim=-1)
    target_logical = torch.cat(right, dim=-1)

    return RelationalRoutingEpisode(
        edges=edges,
        anchor=node_ids.gather(1, anchor_logical),
        target=node_ids.gather(1, target_logical),
        anchor_value=bits.gather(1, anchor_logical),
        target_value=bits.gather(1, target_logical),
        distances=distances,
        queries_per_distance=queries_per_distance,
        num_nodes=num_nodes,
    )
