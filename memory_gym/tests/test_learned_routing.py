"""Controls for a bounded reader of shared dyadic relation states."""

import unittest

import torch
from torch import nn

from memory_gym.experiments.learned_routing import _component_parity, _paired_trap, _trace, _trap_episode
from memory_gym.tasks.learned_relations import generate_learned_relations


class ExactXorCell(nn.Module):
    def forward(self, x, edge):
        return 2 * (x.long() ^ edge.long()) - 1


class LongestScore(nn.Module):
    def forward(self, delta, lengths):
        return lengths.float().expand(len(delta), -1)


class AdditiveCell(nn.Module):
    def forward(self, x, edge):
        return x + edge


class LearnedRoutingTests(unittest.TestCase):
    def test_continuous_trace_feeds_back_probability_on_the_same_path(self):
        episode = generate_learned_relations(128, 2, topology="chain", num_nodes=8,
                                             distances=(2,), queries_per_distance=4)
        hard, hard_reached, hard_contacts, hard_bytes, _ = _trace(episode, "local", None, AdditiveCell(), {2})[2]
        soft, soft_reached, soft_contacts, soft_bytes, _ = _trace(
            episode, "local", None, AdditiveCell(), {2}, continuous=True,
        )[2]
        rows = torch.arange(len(episode.target))[:, None]
        parent = episode.jump_targets[rows, episode.target, 0].long()
        first = episode.jump_parities[rows, episode.target, 0]
        second = episode.jump_parities[rows, parent, 0]
        self.assertTrue(torch.equal(soft, (first.float().sigmoid() + second).sigmoid()))
        self.assertTrue(torch.equal(hard, (first | second).long()))
        self.assertTrue(torch.equal(hard_reached, soft_reached))
        self.assertTrue(torch.equal(hard_contacts, soft_contacts))
        self.assertTrue(torch.equal(hard_bytes, soft_bytes))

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
