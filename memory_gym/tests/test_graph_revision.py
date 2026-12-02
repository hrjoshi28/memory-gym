"""Counterfactual deletion controls for exact editable graph memory."""

import unittest

import torch

from memory_gym.experiments.graph_revision import (
    _delete_mask,
    _endpoints,
    _pack,
    _replay,
    _run_pair,
    _unpack,
    generate_revision_pairs,
)


class GraphRevisionTests(unittest.TestCase):
    def test_same_suffix_selects_the_only_different_prefix_bit(self):
        for kind, deletion_count in (("sparse_incident", 5), ("dense_isolation", 34)):
            ep = generate_revision_pairs(4, 7, 5, kind)
            self.assertEqual(ep.suffix.shape, (7, deletion_count))
            self.assertTrue(torch.equal(ep.prefix[:, 0, :, :2], ep.prefix[:, 1, :, :2]))
            changes = ep.prefix[:, 0, :, 2] != ep.prefix[:, 1, :, 2]
            self.assertEqual(changes.count_nonzero(dim=-1).tolist(), [1] * 7)
            self.assertFalse(changes.gather(1, ep.suffix).any().item())
            self.assertTrue(torch.equal(ep.prefix[:, 0, :, :2][changes].long(), ep.query))

    def test_packing_is_reversible_and_physical(self):
        statuses = torch.randint(2, (5, 35), dtype=torch.uint8, generator=torch.Generator().manual_seed(5))
        packed = _pack(statuses)
        self.assertEqual(packed.untyped_storage().nbytes(), 25)
        self.assertTrue(torch.equal(_unpack(packed, 35), statuses.bool()))

    def test_exact_and_stale_controls(self):
        for kind in ("sparse_incident", "dense_isolation"):
            rows = _run_pair(generate_revision_pairs(12, 5, 4, kind))
            self.assertEqual(rows[0]["opposite_answer_pair_fraction"], 0.0)
            self.assertEqual(rows[-1]["opposite_answer_pair_fraction"], 1.0)
            operators = {row["operator"]: row for row in rows[-1]["operators"]}
            self.assertEqual(operators["packed_current_graph_bfs"]["immediate_accuracy"], 1.0)
            self.assertEqual(operators["insert_only_connectivity_ignores_delete"]["immediate_accuracy"], 0.5)
            self.assertIsNone(operators["insert_only_connectivity_ignores_delete"]["post_repair_accuracy"])
            cached = operators["packed_graph_lazy_index"]
            self.assertEqual(cached["immediate_answer_fraction"], 0.0)
            self.assertIsNone(cached["immediate_accuracy"])
            self.assertEqual(cached["post_repair_accuracy"], 1.0)
            self.assertGreater(cached["repair_neighbor_checks"], 0)
            self.assertEqual(cached["repeat_read_neighbor_checks_without_edits"], 0)

    def test_repeated_delete_is_a_no_op_in_both_exact_states(self):
        width = 4
        pair = generate_revision_pairs(4, 6, width, "sparse_incident")
        archive = pair.prefix.flatten(0, 1)
        first = pair.suffix[:, :1].repeat_interleave(2, dim=0)
        repeated = first.expand(-1, 3)
        edges = _endpoints(width)
        final_states = []
        for deletes in (first, repeated):
            records = edges[deletes].to(torch.uint8)
            records = torch.cat((records, torch.zeros_like(records[..., :1])), dim=-1)
            replayed = _replay(torch.cat((archive, records), dim=1), width)
            with_edits = _pack(archive[..., 2]) & ~_pack(_delete_mask(deletes, len(edges)))
            self.assertTrue(torch.equal(replayed, _unpack(with_edits, len(edges))))
            final_states.append(replayed)
        self.assertTrue(torch.equal(*final_states))
