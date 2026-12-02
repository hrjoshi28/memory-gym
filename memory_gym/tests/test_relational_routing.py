"""Check matched hop horizons and independent late-query semantics."""

from __future__ import annotations

import unittest

import torch

from memory_gym.experiments.relational_routing import (
    local_messages,
    path_retention_probability,
    shortcut_messages,
)
from memory_gym.operators.parity_union_find import build_parity_union_find


class RelationalRoutingTests(unittest.TestCase):
    def test_locality_fork_and_shortcuts(self):
        edges = torch.tensor([[[0, 1, 1], [1, 2, 0], [2, 3, 0], [3, 4, 1]]], dtype=torch.uint8)
        anchors, targets = torch.tensor([[0, 0]]), torch.tensor([[4, 4]])
        values = torch.tensor([[0, 1]], dtype=torch.uint8)
        local = local_messages(edges, 5, anchors, values, targets, (0, 1, 2, 3, 4))
        shortcuts = shortcut_messages(edges, 5, anchors, values, targets, (0, 1, 2))
        for step in (0, 1, 2, 3):
            self.assertTrue(torch.equal(local[step], torch.zeros(1, 2)))
        self.assertTrue(torch.equal(local[4], torch.tensor([[1., -1.]])))
        for step in (0, 1, 2):
            self.assertTrue(torch.equal(shortcuts[step], local[2 ** step]))

    def test_anchor_evidence_does_not_leak_to_another_query(self):
        edges = torch.tensor([[[1, 2, 0], [255, 254, 1]]], dtype=torch.uint8)
        anchors, targets = torch.tensor([[0, 1, 255]]), torch.tensor([[2, 2, 254]])
        values = torch.tensor([[0, 1, 1]], dtype=torch.uint8)
        state = build_parity_union_find(edges, 256)
        predictions, known = state.read(anchors, values, targets)
        self.assertEqual(state.bytes_per_history(), 288)
        self.assertEqual(known.tolist(), [[False, True, True]])
        self.assertEqual(predictions.tolist(), [[0, 1, 0]])
        local = local_messages(edges, 256, anchors, values, targets, (1,))
        self.assertEqual(local[1].tolist(), [[0., -1., 1.]])
        contradictory = torch.tensor([[[1, 2, 0], [1, 2, 1]]], dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            build_parity_union_find(contradictory, 3)

    def test_retention_counts_order_independent_subset(self):
        self.assertAlmostEqual(path_retention_probability(10, 5, 2), 2 / 9)
        self.assertEqual(path_retention_probability(10, 5, 6), 0.0)
        self.assertEqual(path_retention_probability(10, 10, 10), 1.0)


if __name__ == "__main__":
    unittest.main()
