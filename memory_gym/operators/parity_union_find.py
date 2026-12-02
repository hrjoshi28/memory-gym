"""Exact streaming connectivity control for consistent binary XOR constraints."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _get_bit(bits, node: int) -> int:
    return (int(bits[node // 8]) >> (node % 8)) & 1


def _set_bit(bits, node: int, value: int) -> None:
    byte, shift = divmod(node, 8)
    bits[byte] = (int(bits[byte]) & ~(1 << shift)) | (value << shift)


def _find(parent, parity, node: int) -> tuple[int, int]:
    """Find the root and xor to it, flattening the traversed path in place."""
    root = node
    xor_to_root = 0
    while (next_node := int(parent[root])) != root:
        xor_to_root ^= _get_bit(parity, root)
        root = next_node

    relative = xor_to_root
    while (next_node := int(parent[node])) != node:
        edge_parity = _get_bit(parity, node)
        parent[node] = root
        _set_bit(parity, node, relative)
        relative ^= edge_parity
        node = next_node
    return root, xor_to_root


def _as_cpu_indices(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    if tensor.ndim != 2 or tensor.shape[0] != batch_size:
        raise ValueError("Anchors and targets must have shape (batch, count).")
    if tensor.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("Anchors and targets must contain integer node indices.")
    return tensor.to(device="cpu", dtype=torch.long)


@dataclass
class ParityUnionFind:
    """One uint8 parent and one packed xor bit per node.

    A final pass flattens each component. Reads propagate one late anchor per
    query and leave the persistent state unchanged.
    """

    parents: torch.Tensor
    parity: torch.Tensor

    def bytes_per_history(self) -> int:
        return (
            self.parents.untyped_storage().nbytes() + self.parity.untyped_storage().nbytes()
        ) // len(self.parents)

    def _lookup(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if ((indices < 0) | (indices >= self.parents.shape[1])).any():
            raise ValueError("Anchor or target node is outside the graph.")
        roots = self.parents.gather(1, indices).long()
        bytes_at_index = self.parity.gather(1, indices // 8)
        xor_to_root = ((bytes_at_index >> (indices % 8)) & 1).to(torch.uint8)
        return roots, xor_to_root

    def read(
        self, anchors: torch.Tensor, anchor_values: torch.Tensor, targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read paired (anchor, value, target) queries of shape (batch, queries)."""
        batch_size = len(self.parents)
        anchor_indices = _as_cpu_indices(anchors, batch_size)
        target_indices = _as_cpu_indices(targets, batch_size)
        if anchors.shape != targets.shape:
            raise ValueError("Each target requires one paired anchor.")
        if anchor_values.shape != anchors.shape or anchor_values.dtype not in (
            torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        ):
            raise ValueError("Anchor values must be binary integers with the same shape as anchors.")
        values = anchor_values.cpu()
        if ((values != 0) & (values != 1)).any():
            raise ValueError("Anchor values must be binary integers.")
        anchor_root, anchor_parity = self._lookup(anchor_indices)
        target_root, target_parity = self._lookup(target_indices)

        known = anchor_root == target_root
        pred = torch.where(known, values.to(torch.uint8) ^ anchor_parity ^ target_parity, 0)
        return pred.to(targets.device), known.to(targets.device)


def build_parity_union_find(edges: torch.Tensor, num_nodes: int) -> ParityUnionFind:
    """Stream packed [left, right, xor] records through a CPU union-find.

    MPS inputs are copied to CPU before the classical pointer operations.
    Tensor payload accounting covers the graph state, with input transport
    and temporary computations treated as separate resources.
    """
    if not 1 <= num_nodes <= 256:
        raise ValueError("Packed uint8 node indices require between 1 and 256 nodes.")
    if edges.ndim != 3 or edges.shape[-1] != 3 or edges.shape[0] == 0 or edges.dtype != torch.uint8:
        raise ValueError("Expected packed uint8 edges of shape (nonempty batch, steps, 3).")
    records = edges.cpu().numpy()
    batch_size = len(records)
    parent_tensor = torch.arange(num_nodes).to(torch.uint8).repeat(batch_size, 1)
    parity_tensor = torch.zeros(batch_size, (num_nodes + 7) // 8, dtype=torch.uint8)
    parents, parities = parent_tensor.numpy(), parity_tensor.numpy()
    for parent, parity, stream in zip(parents, parities, records, strict=True):
        for raw_left, raw_right, raw_rhs in stream:
            left, right, rhs = int(raw_left), int(raw_right), int(raw_rhs)
            if left >= num_nodes or right >= num_nodes or rhs > 1:
                raise ValueError("Edge node is outside the graph or its xor is not binary.")
            left_root, left_parity = _find(parent, parity, left)
            right_root, right_parity = _find(parent, parity, right)
            root_parity = left_parity ^ right_parity ^ rhs
            if left_root == right_root:
                if root_parity:
                    raise ValueError("The edge stream has inconsistent XOR constraints.")
            else:
                high_root, low_root = max(left_root, right_root), min(left_root, right_root)
                parent[low_root] = high_root
                _set_bit(parity, low_root, root_parity)

        for node in range(num_nodes):
            _find(parent, parity, node)

    return ParityUnionFind(parent_tensor, parity_tensor)
