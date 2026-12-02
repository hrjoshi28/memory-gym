"""Read/edit workloads for packed relations and compiled prefix parity."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from memory_gym.device import resolve_device, synchronize
from memory_gym.tasks.generators import _make_generator

SEED_START = 78500
CYCLES = 8
READS_PER_EDIT = (1, 16)
EDIT_GROUPS = (1, 4)
POLICIES = ("raw_interval", "eager_prefix", "lazy_prefix", "threshold_prefix", "fenwick_interval")


def _pack(values: torch.Tensor, bits: int) -> torch.Tensor:
    per_byte = 8 // bits
    padded = torch.nn.functional.pad(values, (0, (-values.shape[-1]) % per_byte))
    shifts = torch.arange(per_byte, dtype=torch.int32, device=values.device) * bits
    return (padded.reshape(len(values), -1, per_byte).int() << shifts).sum(-1, dtype=torch.int32).byte()


def _unpack(data: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    shifts = torch.arange(8 // bits, dtype=torch.int32, device=data.device) * bits
    return ((data.int().unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(1)[:, :count]


def _compile(edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # A zero code is absent. Codes 1 and 2 are present with parity 0 and 1.
    components = torch.nn.functional.pad((edges == 0).cumsum(1, dtype=torch.int32), (1, 0)).byte()
    prefixes = torch.nn.functional.pad((edges == 2).cumsum(1, dtype=torch.int32) & 1, (1, 0))
    return components, _pack(prefixes, 1)


def _query_compiled(index, queries):
    components, prefixes = index
    u, v = queries.unbind(-1)
    encoded_u = prefixes.gather(1, u // 8).int() >> (u % 8).int()
    encoded_v = prefixes.gather(1, v // 8).int() >> (v % 8).int()
    known = components.gather(1, u) == components.gather(1, v)
    return torch.where(known, (encoded_u ^ encoded_v) & 1, -1)


def _update(data, position, code):
    slot = (position // 4).unsqueeze(-1)
    shift = ((position % 4) * 2).int().unsqueeze(-1)
    earlier = data.gather(1, slot).int()
    next_byte = (earlier & ~(3 << shift)) | (code.int().unsqueeze(-1) << shift)
    data.scatter_(1, slot, next_byte.byte())
    return ((earlier >> shift) & 3).squeeze(-1)


def _fenwick_build(edges):
    # Each node contains the count of missing edges shifted left by one
    # and the XOR of its block in the low bit. Both fit in int16.
    right = torch.arange(1, edges.shape[1] + 1, device=edges.device)
    left = right - (right & -right)
    missing = torch.nn.functional.pad((edges == 0).cumsum(1, dtype=torch.int32), (1, 0))
    parity = torch.nn.functional.pad((edges == 2).cumsum(1, dtype=torch.int32) & 1, (1, 0))
    return (((missing[:, right] - missing[:, left]) << 1) | (parity[:, right] ^ parity[:, left])).short()


def _fenwick_update(tree, position, prior, code):
    count = tree.shape[1]
    cursor = position + 1
    missing_delta = (code == 0).int() - (prior == 0).int()
    parity_delta = ((prior == 2) ^ (code == 2)).int()
    edits = prior != code
    probes = torch.zeros_like(cursor, dtype=torch.int32)
    for _ in range(count.bit_length()):
        active = edits & (cursor <= count)
        index = (cursor.clamp_max(count) - 1)[:, None]
        block = tree.gather(1, index).squeeze(-1).int()
        revised = (((block >> 1) + missing_delta) << 1) | ((block & 1) ^ parity_delta)
        tree.scatter_(1, index, torch.where(active, revised, block).short()[:, None])
        probes += active.int()
        cursor = cursor + (cursor & -cursor)
    return probes


def _fenwick_query(tree, queries):
    cursor = queries.flatten(1)
    missing = torch.zeros_like(cursor, dtype=torch.int32)
    parity = torch.zeros_like(missing)
    probes = torch.zeros_like(missing)
    for _ in range(tree.shape[1].bit_length()):
        active = cursor > 0
        block = tree.gather(1, (cursor - 1).clamp_min(0)).int()
        missing += torch.where(active, block >> 1, 0)
        parity ^= torch.where(active, block & 1, 0)
        probes += active.int()
        cursor = cursor - (cursor & -cursor)
    left, right = missing.reshape_as(queries).unbind(-1)
    p, q = parity.reshape_as(queries).unbind(-1)
    return torch.where(left == right, p ^ q, -1), probes.reshape_as(queries).sum(-1, dtype=torch.int32)


def _query_interval(edges, queries):
    start, stop = queries.sort(dim=-1).values.unbind(-1)
    positions = torch.arange(edges.shape[-1], device=edges.device)[None, None]
    interval = (positions >= start[..., None]) & (positions < stop[..., None])
    unknown = interval & (edges[:, None] == 0)
    first_missing = torch.where(unknown, positions, stop[..., None]).amin(-1)
    known = first_missing == stop
    answer = ((edges[:, None] == 2) & interval).sum(-1, dtype=torch.int32) & 1
    # Charge a packed-byte scan until the first missing edge or the endpoint.
    visited_stop = torch.where(known, stop, first_missing + 1)
    reads = torch.where(start == stop, 0, (visited_stop - 1) // 4 - start // 4 + 1)
    maximum_reads = torch.where(start == stop, 0, (stop - 1) // 4 - start // 4 + 1)
    return torch.where(known, answer, -1), reads, maximum_reads


def _trace(seed, batch_size, nodes, device):
    generator = _make_generator(seed)
    initial = torch.randint(1, 3, (batch_size, nodes - 1), generator=generator)
    positions = torch.randint(nodes - 1, (batch_size, CYCLES), generator=generator).repeat_interleave(4, dim=1)
    replacement = torch.randint(1, 3, (batch_size, CYCLES), generator=generator)
    codes = torch.stack((torch.zeros_like(replacement), replacement, 3 - replacement, 3 - replacement), dim=-1)
    codes = codes.flatten(1)
    # Edit locations/order and query pairs are paired across scheduling variants.
    first = torch.randint(nodes, (batch_size, CYCLES * 4, max(READS_PER_EDIT)), generator=generator)
    offset = torch.randint(1, nodes, first.shape, generator=generator)
    queries = torch.stack((first, (first + offset) % nodes), -1)
    return tuple(t.to(device) for t in (initial, positions, codes, queries))


@torch.inference_mode()
def _run_trace(initial, positions, codes, queries, group_size, reads_per_edit):
    batch, edges = initial.shape
    device = initial.device
    history = _pack(initial, 2)
    initial_index = _compile(initial)
    raw_bytes = history.untyped_storage().nbytes() // batch
    index_bytes = sum(t.untyped_storage().nbytes() for t in initial_index) // batch
    compile_bytes = raw_bytes + index_bytes
    fenwick = _fenwick_build(initial)
    fenwick_bytes = fenwick.untyped_storage().nbytes() // batch
    indexes = [initial_index, *(tuple(torch.zeros_like(t) for t in initial_index) for _ in range(2))]
    dirty = [torch.full((batch,), i > 0, dtype=torch.bool, device=device) for i in range(len(indexes))]
    rebuilds = torch.zeros((len(indexes), batch), dtype=torch.int32, device=device)
    rebuilds[0].fill_(1)
    read_bytes = torch.zeros((len(POLICIES), batch), dtype=torch.int32, device=device)
    raw_queries = torch.zeros_like(read_bytes)
    threshold_debt = torch.zeros(batch, dtype=torch.int32, device=device)
    effective = torch.zeros(batch, dtype=torch.int32, device=device)
    fenwick_edits = torch.zeros_like(effective)
    disconnected = torch.zeros((), dtype=torch.int32, device=device)
    reference = initial.clone()
    num_edits = positions.shape[1]

    def refresh(which, mask):
        candidate = _compile(_unpack(history, 2, edges))
        indexes[which] = tuple(
            torch.where(mask[:, None], fresh, old) for old, fresh in zip(indexes[which], candidate, strict=True)
        )
        rebuilds[which].add_(mask.int())
        dirty[which] &= ~mask

    for start in range(0, num_edits, group_size):
        end = min(start + group_size, num_edits)
        for step in range(start, end):
            prior = _update(history, positions[:, step], codes[:, step])
            changed = prior != codes[:, step]
            effective += changed.int()
            fenwick_edits += _fenwick_update(fenwick, positions[:, step], prior, codes[:, step])
            reference.scatter_(1, positions[:, step:step + 1], codes[:, step:step + 1])
            dirty = [flag | changed for flag in dirty]
            threshold_debt = torch.where(changed, 0, threshold_debt)
            refresh(0, dirty[0])

        batch_queries = queries[:, start:end, :reads_per_edit].reshape(batch, -1, 2)
        observed_edges = _unpack(history, 2, edges)
        if not torch.equal(observed_edges.long(), reference):
            raise AssertionError("Packed writer diverged from the reference assignments.")
        # Reference builds fresh prefix relations independently from the raw writer.
        truth = _query_compiled(_compile(reference), batch_queries)
        raw, raw_cost, optimistic_raw_cost = _query_interval(observed_edges, batch_queries)
        disconnected += (truth < 0).sum(dtype=torch.int32)
        refresh(1, dirty[1])
        # Use endpoint separation as an upper bound for the raw path scan. The
        # online policy observes no future edit or query and learns no weights.
        debt = threshold_debt[:, None] + (optimistic_raw_cost - 4).clamp_min(0).cumsum(1, dtype=torch.int32)
        threshold_refresh = dirty[2] & (debt[:, -1] >= compile_bytes)
        threshold_use_index = ~dirty[2][:, None] | (debt >= compile_bytes)
        refresh(2, threshold_refresh)
        threshold_debt = torch.where(dirty[2], debt[:, -1], 0)
        eager = _query_compiled(indexes[0], batch_queries)
        lazy = _query_compiled(indexes[1], batch_queries)
        threshold_index = _query_compiled(indexes[2], batch_queries)
        threshold = torch.where(threshold_use_index, threshold_index, raw)
        fenwick_answer, fenwick_query_nodes = _fenwick_query(fenwick, batch_queries)
        for prediction in (raw, eager, lazy, threshold, fenwick_answer):
            if not torch.equal(prediction, truth):
                raise AssertionError("A reader returned stale or incorrect parity.")
        read_bytes[0] += raw_cost.sum(1, dtype=torch.int32)
        read_bytes[1] += 4 * batch_queries.shape[1]
        read_bytes[2] += 4 * batch_queries.shape[1]
        read_bytes[3] += torch.where(threshold_use_index, 4, raw_cost).sum(1, dtype=torch.int32)
        read_bytes[4] += 2 * fenwick_query_nodes.sum(1, dtype=torch.int32)
        raw_queries[0] += batch_queries.shape[1]
        raw_queries[3] += (~threshold_use_index).sum(1, dtype=torch.int32)

    rebuilds = torch.nn.functional.pad(rebuilds, (0, 0, 1, 1))
    charged_edits = num_edits + effective
    state_traffic = compile_bytes * rebuilds
    state_traffic[4] = raw_bytes + fenwick_bytes + 4 * fenwick_edits
    totals = (read_bytes + charged_edits + state_traffic).sum(1, dtype=torch.int32)
    rebuilds[4].fill_(1)
    return {
        "query_bytes": read_bytes.sum(1, dtype=torch.int32).tolist(),
        "raw_queries": raw_queries.sum(1, dtype=torch.int32).tolist(),
        "rebuilds": rebuilds.sum(1, dtype=torch.int32).tolist(),
        "total_bytes": totals.tolist(),
        "effective_edits": int(effective.sum(dtype=torch.int32)),
        "disconnected_queries": int(disconnected),
        "raw_state_bytes": raw_bytes,
        "index_bytes": index_bytes,
        "fenwick_bytes": fenwick_bytes,
        "fenwick_update_nodes": int(fenwick_edits.sum(dtype=torch.int32)),
    }


def run_parity_workload(device: torch.device, *, seed_count: int, batch_size: int) -> dict:
    """Compare exact read/repair policies over paired workloads."""
    if seed_count < 1 or batch_size < 1:
        raise ValueError("Seed count and batch size must be positive.")
    rows = []
    histories = seed_count * batch_size
    for nodes in (64, 256):
        batches = [_trace(seed, batch_size, nodes, device) for seed in range(SEED_START, SEED_START + seed_count)]
        for reads_per_edit in READS_PER_EDIT:
            for group_size in EDIT_GROUPS:
                measures = [_run_trace(*trace, group_size, reads_per_edit) for trace in batches]
                raw_bytes = measures[0]["raw_state_bytes"]
                index_bytes = measures[0]["index_bytes"]
                fenwick_bytes = measures[0]["fenwick_bytes"]
                state_bytes = (0, index_bytes, index_bytes, index_bytes, fenwick_bytes)
                policy_bytes = (0, 0, 1, 5, 0)
                operators = []
                for i, name in enumerate(POLICIES):
                    aggregates = {
                        key: sum(row[key][i] for row in measures)
                        for key in ("query_bytes", "raw_queries", "rebuilds", "total_bytes")
                    }
                    operators.append({
                        "policy": name,
                        "persistent_bytes_per_history": raw_bytes + state_bytes[i] + policy_bytes[i],
                        "policy_metadata_bytes_per_history": policy_bytes[i],
                        "query_accuracy_including_unreachable": 1.0,
                        "mean_query_record_bytes": aggregates["query_bytes"] / histories,
                        "mean_index_builds_including_initial_build": aggregates["rebuilds"] / histories,
                        "mean_queries_answered_by_raw_interval": aggregates["raw_queries"] / histories,
                        "mean_total_logical_bytes": aggregates["total_bytes"] / histories,
                    })
                rows.append({
                    "nodes": nodes, "histories": histories,
                    "edit_requests_per_history": CYCLES * 4,
                    "mean_effective_edits": sum(row["effective_edits"] for row in measures) / histories,
                    "reads_per_edit": reads_per_edit, "consecutive_edits_per_read_block": group_size,
                    "mean_unreachable_queries": sum(row["disconnected_queries"] for row in measures) / histories,
                    "packed_edge_bytes_per_history": raw_bytes,
                    "component_parity_index_bytes_per_history": index_bytes,
                    "fenwick_tree_bytes_per_history": fenwick_bytes,
                    "mean_fenwick_update_node_touches": sum(row["fenwick_update_nodes"] for row in measures) / histories,
                    "operators": operators,
                })
    return {
        "seed_start": SEED_START, "seed_count": seed_count, "batch_size": batch_size,
        "schedule": "The prefix is all-present and eager prefix and the incremental Fenwick tree both build immediately. Each four-edit cycle deletes, reinserts, flips and duplicates one edge assignment. Edit order and ordered query endpoints are shared across schedules; the read-visible graph can change with interleaving.",
        "resource_scope": "Counts logical packed data byte loads and stores on an ordered path. Policy metadata occupies one dirty-flag byte for lazy and one flag plus four byte debt for threshold. The byte-work metric excludes policy bookkeeping. Raw reads scan through the first missing edge or the target. Direct reads are charged four byte accesses. Edits charge one byte read and one write if effective. Each index build charges the packed edges read and index bytes written. Fenwick nodes store missing-edge counts and parity together in int16. Each active update node charges four bytes for load and store and each read node charges a two-byte load. Batching, tensor scratch, CPU/GPU transport, dispatch, and hardware timings are separate.",
        "threshold_policy": "A deterministic online policy compiles when cumulative optimistic raw-byte savings reach the index build cost after an effective edit. The optimism comes from query endpoint distance, without inspecting dropped edges.",
        "worlds": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed-count", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.seed_count, args.batch_size) < 1:
        parser.error("Seed and batch counts must be positive.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study.")
    options = {"seed_count": args.seed_count, "batch_size": args.batch_size}
    start = perf_counter()
    results = run_parity_workload(device, **options)
    synchronize(device)
    output = {
        "meta": {
            "device": str(device), "torch": torch.__version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "mps_cpu_fallback": "0" if device.type == "mps" else None,
            "runtime_seconds_before_cpu_reference": perf_counter() - start,
        },
        **results,
    }
    if args.verify_cpu and device.type != "cpu":
        if results != run_parity_workload(torch.device("cpu"), **options):
            raise AssertionError("CPU and accelerator workload counts differ.")
        output["cpu_reference"] = {"counts_and_payloads_equal": True}
    encoded = json.dumps(output, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(f"Parity workload on {device} → {args.output}")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
