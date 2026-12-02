"""Focused correctness and accounting checks for revision of ordered parity paths."""

import unittest

import torch

from memory_gym.experiments.parity_workload import (
    _compile,
    _fenwick_build,
    _fenwick_query,
    _fenwick_update,
    _offline_prefix_cost,
    _pack,
    _query_compiled,
    _query_interval,
    _run_trace,
    _threshold_reads,
    _trace,
    _unpack,
    _update,
)


class ParityWorkloadTests(unittest.TestCase):
    def test_packed_edits_are_isolated_and_duplicate_deletes_are_noops(self):
        edges = torch.tensor([[1, 2, 1, 1, 2], [2, 1, 2, 2, 1]])
        data = _pack(edges, 2)
        self.assertEqual(data.untyped_storage().nbytes(), 4)
        position, absent = torch.tensor([3, 4]), torch.zeros(2, dtype=torch.long)
        self.assertEqual(_update(data, position, absent).tolist(), [1, 1])
        self.assertEqual(_update(data, position, absent).tolist(), [0, 0])
        self.assertEqual(_unpack(data, 2, 5).tolist(), [[1, 2, 1, 0, 2], [2, 1, 2, 2, 0]])

    def test_prefix_read_respects_component_membership_and_late_pair_order(self):
        edges = torch.tensor([[2, 1, 0, 2, 2]])
        queries = torch.tensor([[[2, 0], [3, 5], [0, 5], [3, 3], [2, 3]]])
        expected = [[1, 0, -1, 0, -1]]
        self.assertEqual(_query_compiled(_compile(edges), queries).tolist(), expected)
        raw, scans, ceiling = _query_interval(edges, queries)
        self.assertEqual(raw.tolist(), expected)
        self.assertEqual(scans.tolist(), [[1, 2, 1, 0, 1]])
        self.assertEqual(ceiling.tolist(), [[1, 2, 2, 0, 1]])

    def test_fenwick_preserves_exact_answers_under_deletion_reinsertion_and_flip(self):
        edges = torch.tensor([[2, 1, 0, 2, 2], [0, 0, 1, 1, 2]])
        tree = _fenwick_build(edges)
        self.assertEqual(tree.untyped_storage().nbytes(), 20)
        choices = torch.cartesian_prod(torch.arange(6), torch.arange(6)).expand(2, -1, -1)
        positions = torch.tensor([2, 0])
        for new in (torch.tensor([1, 2]), torch.tensor([2, 1]), torch.tensor([0, 0]), torch.tensor([0, 0])):
            prior = edges.gather(1, positions[:, None]).squeeze(-1)
            probes = _fenwick_update(tree, positions, prior, new)
            self.assertEqual(probes.tolist(), [2, 3] if not torch.equal(prior, new) else [0, 0])
            edges.scatter_(1, positions[:, None], new[:, None])
            answer, _ = _fenwick_query(tree, choices)
            self.assertTrue(torch.equal(answer, _query_compiled(_compile(edges), choices)))

    def test_grouping_coalesces_exact_lazy_repairs(self):
        trace = _trace(78500, 1, 64, torch.device("cpu"))
        frequent = _run_trace(*trace, 1, 1)
        grouped = _run_trace(*trace, 4, 1)
        self.assertEqual(frequent["effective_edits"], 24)
        self.assertEqual(grouped["effective_edits"], 24)
        self.assertEqual(frequent["rebuilds"][:3], [0, 25, 24])
        self.assertEqual(grouped["rebuilds"][:3], [0, 25, 8])

    def test_actual_scan_threshold_cannot_use_unpaid_scan_cost(self):
        cost = torch.tensor([[10, 10, 1]])
        debt = torch.tensor([0])
        dirty = torch.tensor([True])
        use_index, build, _ = _threshold_reads(cost[:, :2], debt, dirty, 12, observe_after_read=True)
        self.assertEqual(use_index.tolist(), [[False, False]])
        self.assertEqual(build.tolist(), [False])
        use_index, build, _ = _threshold_reads(cost, debt, dirty, 12, observe_after_read=True)
        self.assertEqual(use_index.tolist(), [[False, False, True]])
        self.assertEqual(build.tolist(), [True])

    def test_offline_comparator_can_wait_through_cheap_reads_before_buying(self):
        raw, indexed = _offline_prefix_cost(torch.tensor([[1, 1]]), torch.tensor([0]), torch.tensor([1000]), 12)
        raw, indexed = _offline_prefix_cost(torch.tensor([[20, 20]]), raw, indexed, 12)
        self.assertEqual(raw.tolist(), [42])
        self.assertEqual(indexed.tolist(), [22])


if __name__ == "__main__":
    unittest.main()
