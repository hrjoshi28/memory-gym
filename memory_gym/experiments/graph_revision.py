"""Paired deletion controls for compiled connectivity and revision-ready state."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from memory_gym.device import resolve_device, synchronize
from memory_gym.tasks.generators import _make_generator

SEED_START = 66000
SIZES = (8, 16, 32)
SUFFIXES = ("sparse_incident", "dense_isolation")


@dataclass(frozen=True)
class RevisionPair:
    """Public prefix slots and one common deletion suffix per paired history."""

    width: int
    prefix: torch.Tensor  # (paired histories, 2, prefix slots, u/v/active)
    suffix: torch.Tensor  # (paired histories, deletion count, public slot IDs)
    query: torch.Tensor  # (paired histories, u/v)

    def to(self, device: torch.device) -> RevisionPair:
        return RevisionPair(self.width, self.prefix.to(device), self.suffix.to(device), self.query.to(device))


def _endpoints(width: int, device=None) -> torch.Tensor:
    leaves = torch.arange(2 * width, device=device)
    cross = torch.cartesian_prod(leaves[:width], leaves[width:])
    backbone = torch.stack((leaves, torch.full_like(leaves, 2 * width)), dim=-1)
    return torch.cat((cross, backbone))


def generate_revision_pairs(seed: int, batch_size: int, width: int, suffix: str) -> RevisionPair:
    """Fork exactly one optional edge after sampling identical other prefix bits."""
    if not 1 <= width <= 127 or batch_size < 1 or suffix not in SUFFIXES:
        raise ValueError("Use width 1 through 127, a positive batch size, and a supported suffix.")
    generator = _make_generator(seed)
    cross = width ** 2
    edges = _endpoints(width)
    chosen = torch.randint(cross, (batch_size,), generator=generator, device="cpu")
    other_bits = torch.randint(2, (batch_size, cross), generator=generator, dtype=torch.uint8, device="cpu")
    status = torch.cat((other_bits, torch.ones(batch_size, 2 * width, dtype=torch.uint8)), dim=-1)
    forks = status[:, None, :].repeat(1, 2, 1)
    rows = torch.arange(batch_size)
    forks[rows, 0, chosen] = 0
    forks[rows, 1, chosen] = 1
    positions = torch.arange(len(edges)).expand(batch_size, -1)
    if suffix == "sparse_incident":
        left = chosen // width
        eligible = ((positions < cross) & (positions // width == left[:, None])) | (
            positions == cross + left[:, None]
        )
        length = width
    else:
        eligible = torch.ones_like(positions, dtype=torch.bool)
        length = len(edges) - 1
    eligible &= positions != chosen[:, None]
    order = torch.rand(positions.shape, generator=generator, device="cpu").masked_fill(~eligible, 2)
    suffix_slots = order.argsort(dim=-1)[:, :length].contiguous()
    repeated_edges = edges.to(torch.uint8).expand(batch_size, 2, -1, -1)
    prefix = torch.cat((repeated_edges, forks[..., None]), dim=-1)
    return RevisionPair(width, prefix, suffix_slots, edges[chosen])


def _bit_weights(device: torch.device) -> torch.Tensor:
    return 1 << torch.arange(8, dtype=torch.int32, device=device)


def _pack(status: torch.Tensor) -> torch.Tensor:
    padded = torch.nn.functional.pad(status, (0, (-status.shape[-1]) % 8))
    bits = padded.view(status.shape[0], -1, 8).to(torch.int32)
    return (bits * _bit_weights(status.device)).sum(-1, dtype=torch.int32).to(torch.uint8)


def _unpack(payload: torch.Tensor, slots: int) -> torch.Tensor:
    values = payload.to(torch.int32).unsqueeze(-1)
    return ((values & _bit_weights(payload.device)) != 0).flatten(1)[:, :slots]


def _delete_mask(deletions: torch.Tensor, slots: int) -> torch.Tensor:
    mask = torch.zeros((len(deletions), slots), dtype=torch.bool, device=deletions.device)
    return mask.scatter_(1, deletions, True)


def _adjacency(status: torch.Tensor, edges: torch.Tensor, nodes: int) -> torch.Tensor:
    graph = torch.zeros((len(status), nodes, nodes), dtype=torch.bool, device=status.device)
    u, v = edges.unbind(-1)
    graph[:, u, v] = status
    graph[:, v, u] = status
    return graph


def _query_bfs(graph: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Exact dense reachability, counting full neighbor matrices scanned."""
    rows = torch.arange(len(query), device=query.device)
    reached = torch.zeros(graph.shape[:2], dtype=torch.bool, device=graph.device)
    reached[rows, query[:, 0]] = True
    for rounds in range(1, graph.shape[-1]):
        expanded = reached | (graph & reached[:, None, :]).any(dim=-1)
        if torch.equal(expanded, reached):
            break
        reached = expanded
    return reached[rows, query[:, 1]], rounds


def _component_index(graph: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Build labels from the current graph by propagating minimum vertex IDs."""
    nodes = graph.shape[-1]
    labels = torch.arange(nodes, dtype=torch.int32, device=graph.device).expand(len(graph), -1)
    for rounds in range(1, nodes):
        expanded = torch.minimum(labels, torch.where(graph, labels[:, None, :], nodes).amin(dim=-1))
        if torch.equal(expanded, labels):
            break
        labels = expanded
    return labels.to(torch.uint8), rounds


def _query_index(labels: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    codes = labels.gather(1, query)
    return codes[:, 0] == codes[:, 1]


def _record_slots(records: torch.Tensor, width: int) -> torch.Tensor:
    left = records[..., 0].long()
    right = records[..., 1].long()
    return torch.where(right == 2 * width, width ** 2 + left, width * left + (right - width))


def _replay(archive: torch.Tensor, width: int) -> torch.Tensor:
    # The full-history control receives a fixed-order assignment prefix and
    # an arbitrary idempotent deletion suffix, exactly as the packed writer.
    slots = width ** 2 + 2 * width
    status = archive[:, :slots, 2].bool()
    return status.scatter_(1, _record_slots(archive[:, slots:], width), False)


def _accuracy(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return (prediction == target).count_nonzero().item() / target.numel()


@torch.inference_mode()
def _run_pair(pair: RevisionPair) -> list[dict]:
    width = pair.width
    nodes = 2 * width + 1
    device = pair.prefix.device
    archive = pair.prefix.flatten(0, 1).clone(memory_format=torch.contiguous_format)
    batch, slots, _ = archive.shape
    query = pair.query.repeat_interleave(2, dim=0)
    deletions = pair.suffix.repeat_interleave(2, dim=0)
    edges = _endpoints(width, device)
    records = edges[deletions].to(torch.uint8)
    records = torch.cat((records, torch.zeros_like(records[..., :1])), dim=-1)
    packed = _pack(archive[..., 2])
    initial_graph = _adjacency(_unpack(packed, slots), edges, nodes)
    stale_labels, initial_passes = _component_index(initial_graph)
    cached_labels = stale_labels.clone()
    dirty = torch.zeros(batch, dtype=torch.uint8, device=device)
    offsets = (0, *sorted({1, (len(pair.suffix[0]) + 1) // 2, len(pair.suffix[0])}))
    start = 0
    checkpoints = []

    for probes, offset in enumerate(offsets):
        edits = offset - start
        was_dirty = edits > 0
        if edits:
            archive = torch.cat((archive, records[:, start:offset]), dim=1)
            packed.bitwise_and_(~_pack(_delete_mask(deletions[:, start:offset], slots)))
            dirty.fill_(1)

        exact_status = _replay(archive, width)
        packed_status = _unpack(packed, slots)
        if not torch.equal(exact_status, packed_status):
            raise AssertionError("The packed graph and archived records disagree after revision.")
        graph = _adjacency(packed_status, edges, nodes)
        archive_answer, bfs_passes = _query_bfs(_adjacency(exact_status, edges, nodes), query)
        packed_answer, packed_bfs_passes = _query_bfs(graph, query)
        if was_dirty:
            cached_labels, repair_passes = _component_index(graph)
            dirty.zero_()
        else:
            repair_passes = 0
        repaired_answer = _query_index(cached_labels, query)
        if not torch.equal(archive_answer, packed_answer) or not torch.equal(archive_answer, repaired_answer):
            raise AssertionError("Exact reachability decoders disagree.")
        if offset == 0 and not archive_answer.all().item():
            raise AssertionError("The hub must make every chosen query reachable before revision.")
        if offset == offsets[-1]:
            answer_bits = torch.arange(batch, device=device).remainder(2).bool()
            if not torch.equal(archive_answer, answer_bits):
                raise AssertionError("The common suffix must reveal exactly the chosen prefix bit.")

        stale_answer = _query_index(stale_labels, query)
        packed_bytes = packed.untyped_storage().nbytes() // batch
        cached_bytes = packed_bytes + (cached_labels.untyped_storage().nbytes() + dirty.untyped_storage().nbytes()) // batch
        paired = archive_answer.view(-1, 2)
        # Count one actual dense graph tensor separately from persistent storage.
        # Component-label repair also materializes a dense int32 candidate tensor.
        bfs_scratch = graph.untyped_storage().nbytes() // batch
        component_scratch = 4 * nodes ** 2
        checkpoints.append({
            "edits_applied": offset,
            "edits_since_previous_probe": edits,
            "opposite_answer_pair_fraction": (paired[:, 0] != paired[:, 1]).count_nonzero().item() / len(paired),
            "lazy_rebuilds_through_checkpoint": probes,
            "rebuilds_if_repaired_after_each_delete": offset,
            "operators": [
                _entry("raw_archive_replay_bfs", size=archive.untyped_storage().nbytes() // batch,
                       replay=archive.shape[1], probes=bfs_passes * nodes ** 2, scratch=bfs_scratch),
                _entry("packed_current_graph_bfs", size=packed_bytes, probes=packed_bfs_passes * nodes ** 2, scratch=bfs_scratch),
                _entry("insert_only_connectivity_ignores_delete", size=stale_labels.untyped_storage().nbytes() // batch,
                       immediate=_accuracy(stale_answer, archive_answer), repaired_accuracy=None,
                       initial=initial_passes * nodes ** 2 if not offset else 0,
                       scratch=component_scratch if not offset else 0),
                _entry("packed_graph_lazy_index", size=cached_bytes, immediate=None if was_dirty else 1.0,
                       coverage=0.0 if was_dirty else 1.0, repair=repair_passes * nodes ** 2,
                       initial=initial_passes * nodes ** 2 if not offset else 0,
                       scratch=component_scratch),
            ],
        })
        start = offset
    return checkpoints


def _entry(name, *, size, immediate=1.0, coverage=1.0, repaired_accuracy=1.0, replay=0, probes=0,
           repair=0, initial=0, scratch=0):
    return {
        "operator": name,
        "immediate_accuracy": immediate,
        "immediate_answer_fraction": coverage,
        "post_repair_accuracy": repaired_accuracy,
        "persistent_bytes_per_history": size,
        "primary_scratch_tensor_bytes_per_history": scratch,
        "raw_records_replayed_on_first_read": replay,
        "raw_records_replayed_on_repeat_read_without_edits": replay,
        "first_read_neighbor_checks": probes,
        "repair_neighbor_checks": repair,
        "repeat_read_neighbor_checks_without_edits": probes,
        "initial_compilation_neighbor_checks": initial,
    }


def run_graph_revision(device: torch.device, *, seed_count: int, batch_size: int) -> dict:
    """Measure matched revision risk, state bytes and repair work."""
    if seed_count < 1 or batch_size < 1:
        raise ValueError("Use positive seed and batch counts.")
    worlds = []
    for width in SIZES:
        for suffix in SUFFIXES:
            batches = [
                _run_pair(generate_revision_pairs(seed, batch_size, width, suffix).to(device))
                for seed in range(SEED_START, SEED_START + seed_count)
            ]
            rows = []
            for batch_rows in zip(*batches, strict=True):
                first = batch_rows[0]
                row = {key: first[key] for key in (
                    "edits_applied", "edits_since_previous_probe", "lazy_rebuilds_through_checkpoint",
                    "rebuilds_if_repaired_after_each_delete",
                )}
                row["opposite_answer_pair_fraction"] = sum(
                    b["opposite_answer_pair_fraction"] for b in batch_rows
                ) / seed_count
                row["operators"] = []
                for operators in zip(*(b["operators"] for b in batch_rows), strict=True):
                    output = {k: operators[0][k] for k in ("operator", "persistent_bytes_per_history")}
                    for key, value in operators[0].items():
                        if key not in output:
                            output[key] = sum(r[key] for r in operators) / seed_count if value is not None else None
                    row["operators"].append(output)
                rows.append(row)
            repairs = [row["operators"][-1]["repair_neighbor_checks"] for row in rows]
            worlds.append({
                "vertices_per_side": width,
                "optional_edge_bits": width ** 2,
                "exact_prefix_lower_bound_bits": width ** 2,
                "raw_prefix_records": width ** 2 + 2 * width,
                "suffix": suffix,
                "paired_histories": seed_count * batch_size,
                "checkpoints": rows,
                "lazy_repair_read_schedules": {
                    "checkpoint_reads_neighbor_checks": sum(repairs),
                    "end_only_read_neighbor_checks": repairs[-1],
                    "checkpoint_rebuild_count": rows[-1]["lazy_rebuilds_through_checkpoint"],
                    "end_only_rebuild_count": 1,
                },
            })
    return {
        "seed_start": SEED_START,
        "seed_count": seed_count,
        "batch_size": batch_size,
        "resource_scope": (
            "Physical persistent tensors; dense neighbor checks count full batched adjacency scans. "
            "Primary scratch reports one dense adjacency tensor for BFS and the dense int32 candidate "
            "tensor for index compilation, excluding other live tensors and allocator overhead. "
            "Archive replay is counted in raw records and cache repair is charged on the first post-edit read. "
            "The insert-only index has no repair path; its post-edit predictions are deliberately stale. "
            "An invalidated exact cache abstains until rebuilt. Final rebuild work depends only on the final "
            "active graph and is reused to evaluate the end-only read schedule."
        ),
        "worlds": worlds,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed-count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--output", type=Path, help="Write JSON results to this path.")
    args = parser.parse_args(argv)
    if min(args.seed_count, args.batch_size) < 1:
        parser.error("Seed and batch counts must be positive.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study.")

    options = {"seed_count": args.seed_count, "batch_size": args.batch_size}
    start = perf_counter()
    result = run_graph_revision(device, **options)
    synchronize(device)
    output = {
        "meta": {
            "device": str(device), "torch": torch.__version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "mps_cpu_fallback": "0" if device.type == "mps" else None,
            "runtime_seconds_before_cpu_reference": perf_counter() - start,
        },
        **result,
    }
    if args.verify_cpu and device.type != "cpu":
        if result != run_graph_revision(torch.device("cpu"), **options):
            raise AssertionError("CPU and accelerator revision metrics or physical payloads differ.")
        output["cpu_reference"] = {"metrics_and_payloads_equal": True}
    encoded = json.dumps(output, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Graph revision on {device} → {args.output}")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
