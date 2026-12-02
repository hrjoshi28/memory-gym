"""Exhaustive, byte-packed capacity control for rule and exception queries."""

from __future__ import annotations

from itertools import product

import torch


def pack_words(words: torch.Tensor, num_bytes: int) -> torch.Tensor:
    """Store each unsigned payload in exactly num_bytes physical uint8 elements."""
    if num_bytes == 0:
        return torch.empty((words.numel(), 0), dtype=torch.uint8, device=words.device)
    shifts = 8 * torch.arange(num_bytes, device=words.device, dtype=torch.int32)
    return ((words[:, None] >> shifts) & 255).to(torch.uint8)


def unpack_words(state: torch.Tensor) -> torch.Tensor:
    shifts = 8 * torch.arange(state.shape[1], device=state.device, dtype=torch.int32)
    return (state.to(torch.int32) << shifts).sum(dim=-1, dtype=torch.int32)


def _count_bits(words: torch.Tensor, width: int) -> torch.Tensor:
    shifts = torch.arange(width, device=words.device, dtype=torch.int32)
    return ((words[:, None] >> shifts) & 1).sum(dtype=torch.int32)


@torch.inference_mode()
def run_packed_capacity(
    device: torch.device,
    *,
    rule_bits: int = 8,
    exception_bits: int = 8,
    batch_size: int = 4096,
) -> dict:
    """Enumerate each history once; evaluate every novel parity mask per history.

    Basis observations reveal the rule coefficients. Public exception addresses
    reveal independent bits. The allocation is public and fixed across histories.
    """
    if not 2 <= rule_bits <= 8 or not 1 <= exception_bits <= 8 or batch_size < 1:
        raise ValueError("Expected 2–8 rule bits, 1–8 exception bits, and a positive batch size.")

    total = rule_bits + exception_bits
    histories = 1 << total
    rule_count = 1 << rule_bits
    rule_mask = rule_count - 1
    queries = torch.tensor(
        [x for x in range(1, rule_count) if x.bit_count() > 1],
        device=device, dtype=torch.int32,
    )
    parities = torch.tensor(
        [i.bit_count() % 2 for i in range(rule_count)], device=device, dtype=torch.int32,
    )
    rows = []
    for num_bytes in range((total + 7) // 8 + 1):
        budget = 8 * num_bytes
        for keep_rule, keep_exception in product(range(rule_bits + 1), range(exception_bits + 1)):
            if keep_rule + keep_exception != min(budget, total):
                continue

            keep_rule_mask = (1 << keep_rule) - 1
            keep_exception_mask = (1 << keep_exception) - 1
            counts = torch.zeros(4, dtype=torch.int32, device=device)
            for start in range(0, histories, batch_size):
                history = torch.arange(start, min(start + batch_size, histories),
                                       device=device, dtype=torch.int32)
                rule, exceptions = history & rule_mask, history >> rule_bits
                payload = (rule & keep_rule_mask) | ((exceptions & keep_exception_mask) << keep_rule)
                state = pack_words(payload, num_bytes)
                if state.untyped_storage().nbytes() != history.numel() * num_bytes:
                    raise AssertionError("Packed state storage exceeds its physical byte budget.")

                decoded = unpack_words(state)
                rule_misses = rule ^ (decoded & keep_rule_mask)
                exception_misses = exceptions ^ (decoded >> keep_rule)
                novel_misses = parities[(rule_misses[:, None] & queries).long()]
                counts += torch.stack((
                    _count_bits(rule_misses, rule_bits),
                    _count_bits(exception_misses, exception_bits),
                    novel_misses.sum(dtype=torch.int32),
                    ((rule_misses | exception_misses) == 0).sum(dtype=torch.int32),
                ))

            observed = counts.tolist()
            missing_rule = rule_bits - keep_rule
            joint_upper = 1 << min(budget, total)
            novel_with_missing = rule_count - (1 << keep_rule) - missing_rule
            expected = [
                histories * missing_rule // 2,
                histories * (exception_bits - keep_exception) // 2,
                histories * novel_with_missing // 2,
                joint_upper,
            ]
            if observed != expected:
                raise AssertionError(f"Packed counts differ from theory: {observed} != {expected}.")
            rows.append({
                "bytes": num_bytes, "stored_rule_bits": keep_rule, "stored_exception_bits": keep_exception,
                "basis_errors": observed[0], "exception_errors": observed[1], "novel_errors": observed[2],
                "joint_successes": observed[3], "joint_success_upper_bound": joint_upper,
                "basis_error": observed[0] / (histories * rule_bits),
                "exception_error": observed[1] / (histories * exception_bits),
                "novel_error": observed[2] / (histories * queries.numel()),
                "joint_success": observed[3] / histories,
            })
    return {
        "histories": histories, "rule_bits": rule_bits, "exception_bits": exception_bits,
        "novel_queries_per_history": queries.numel(), "storage_dtype": "uint8", "rows": rows,
    }


@torch.inference_mode()
def run_hidden_support_capacity(device: torch.device) -> dict:
    """Score a packed code when the locations of rule violations must be stored."""
    rule_bits = 8
    candidate_count = 8
    rule_count = 1 << rule_bits
    shifts = torch.arange(candidate_count, device=device, dtype=torch.int32)
    parity = torch.tensor(
        [i.bit_count() % 2 for i in range(rule_count)], device=device, dtype=torch.int32,
    )
    # The candidates are distinct from the clean basis observations.
    masks = [x for x in range(1, rule_count) if x.bit_count() > 1][:candidate_count]
    candidate_keys = torch.tensor(masks, device=device, dtype=torch.int32)
    worlds = []
    for exception_count in (0, 2, 4):
        supports = [i for i in range(1 << candidate_count) if i.bit_count() == exception_count]
        support_size = len(supports)
        support_by_rank = torch.tensor(supports, device=device, dtype=torch.int32)
        rank_by_support = torch.empty(1 << candidate_count, device=device, dtype=torch.int32)
        rank_by_support[support_by_rank.long()] = torch.arange(
            support_size, device=device, dtype=torch.int32,
        )
        history_count = rule_count * support_size
        history = torch.arange(history_count, device=device, dtype=torch.int32)
        rule = history // support_size
        clean_answers = parity[(rule[:, None] & candidate_keys).long()]
        hidden_support = support_by_rank[(history % support_size).long()]
        observations = clean_answers ^ ((hidden_support[:, None] >> shifts) & 1)

        # The writer has clean basis observations and the raw candidate answers.
        # It recovers the flip mask by comparing those answers to the fitted rule.
        observed_support = ((observations ^ clean_answers) << shifts).sum(dim=-1, dtype=torch.int32)
        source_id = rule * support_size + rank_by_support[observed_support.long()]
        min_bits = (history_count - 1).bit_length()
        rows = []
        for num_bytes in range((min_bits + 7) // 8 + 1):
            state = pack_words(source_id, num_bytes)
            if state.untyped_storage().nbytes() != history_count * num_bytes:
                raise AssertionError("Hidden-support state exceeds its physical byte budget.")
            code = unpack_words(state)
            decoded_rule = code // support_size
            decoded_support = support_by_rank[(code % support_size).long()]
            decoded_answers = parity[(decoded_rule[:, None] & candidate_keys).long()]
            decoded_answers ^= (decoded_support[:, None] >> shifts) & 1
            joint = ((decoded_rule == rule) & (decoded_answers == observations).all(dim=-1))
            successes = joint.sum().item()
            upper = min(1 << (8 * num_bytes), history_count)
            if successes != upper:
                raise AssertionError(f"Packed support counts differ from theory: {successes} != {upper}.")
            rows.append({
                "bytes": num_bytes, "joint_successes": successes, "joint_success_upper_bound": upper,
                "joint_success": successes / history_count,
            })
        worlds.append({
            "exception_count": exception_count, "possible_supports": support_size,
            "histories": history_count, "minimum_exact_bits": min_bits, "rows": rows,
        })
    return {"rule_bits": rule_bits, "candidate_keys": masks, "storage_dtype": "uint8", "worlds": worlds}
