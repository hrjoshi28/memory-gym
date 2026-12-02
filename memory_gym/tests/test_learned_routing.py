"""Controls for a bounded reader of shared dyadic relation states."""

import unittest

import torch
from torch import nn

from memory_gym.experiments.learned_routing import _component_parity, _paired_trap, _trap_episode
from memory_gym.tasks.learned_relations import generate_learned_relations


class ExactXorCell(nn.Module):
    def forward(self, x, edge):
        return 2 * (x.long() ^ edge.long()) - 1


class LongestScore(nn.Module):
    def forward(self, delta, lengths):
        return lengths.float().expand(len(delta), -1)


class LearnedRoutingTests(unittest.TestCase):
    def test_complete_compiler_makes_both_two_jump_decompositions_available(self):
        episode = generate_learned_relations(125, 8, topology="chain", num_nodes=24,
                                             distances=(10,), queries_per_distance=20, retention=0.87)
        rows = torch.arange(len(episode.target))[:, None]

        def reaches(first_slot, second_slot):
            first = episode.jump_targets[rows, episode.target, first_slot].long()
            second = episode.jump_targets[rows, first.clamp_min(0), second_slot]
            return (first >= 0) & (second == episode.anchor)

        self.assertTrue(torch.equal(reaches(3, 1), episode.path_intact))
        self.assertTrue(torch.equal(reaches(1, 3), episode.path_intact))
        relative, known, size = _component_parity(episode)
        self.assertEqual(size, 27)
        self.assertTrue(torch.equal(known, episode.path_intact))
        self.assertTrue(torch.equal((relative ^ episode.anchor_value)[known], episode.target_value[known]))

    def test_same_first_metadata_hides_the_decision_needed_in_trap(self):
        device = torch.device("cpu")
        fixture = _trap_episode(device)
        self.assertEqual(fixture.target_value.reshape(2, -1).sum(-1).tolist(), [512, 512])
        outcome = _paired_trap(device, LongestScore(), ExactXorCell())
        by_method = {row["method"]: row for row in outcome["rows"]}
        self.assertEqual(outcome["relative_assignments_per_geometry"], 1024)
        self.assertEqual(by_method["local"]["paired_anchor_accuracy"], 0.5)
        self.assertEqual(by_method["learned"]["paired_anchor_accuracy"], .75)
        self.assertEqual(by_method["longest_valid"]["certified_fraction_by_geometry"], [1.0, 0.0])
        self.assertEqual(by_method["two_step_lookahead"]["paired_anchor_accuracy"], 1.0)
        self.assertGreater(by_method["two_step_lookahead"]["max_logical_read_bytes"],
                           outcome["two_contact_no_lookahead_byte_budget"])


if __name__ == "__main__":
    unittest.main()
