"""Check physical fact storage and the parity composition task's invariants."""

import unittest

import torch

from memory_gym.tasks.learned_relations import JUMP_LENGTHS, generate_learned_relations


class LearnedRelationsTests(unittest.TestCase):
    def test_compiled_jumps_and_query_truth_match_parent_walks(self):
        episode = generate_learned_relations(
            19, 4, topology="random", num_nodes=50, distances=(1, 3, 12),
            queries_per_distance=9, retention=0.75,
        )
        parents = episode.jump_targets[:, :, 0].tolist()
        edges = episode.jump_parities[:, :, 0].tolist()
        for b in range(len(parents)):
            for source in range(len(parents[b])):
                for slot, length in enumerate(JUMP_LENGTHS):
                    endpoint, parity = self.walk(parents[b], edges[b], source, length)
                    self.assertEqual(episode.jump_targets[b, source, slot].item(), endpoint)
                    self.assertEqual(episode.jump_parities[b, source, slot].item(), parity)
            for q, distance in enumerate((1,) * 9 + (3,) * 9 + (12,) * 9):
                source, anchor = episode.target[b, q].item(), episode.anchor[b, q].item()
                endpoint, parity = self.walk(parents[b], edges[b], source, distance)
                self.assertEqual(episode.depth[b, source] - episode.depth[b, anchor], distance)
                self.assertEqual(episode.path_intact[b, q].item(), endpoint == anchor)
                if endpoint >= 0:
                    self.assertEqual(episode.anchor_value[b, q].item() ^ parity, episode.target_value[b, q].item())

    def test_retention_pairs_same_tree_and_queries_and_redacts_path_bits(self):
        kwargs = dict(seed=48, batch_size=4, topology="binary", num_nodes=63,
                      distances=(1, 5), queries_per_distance=16)
        full = generate_learned_relations(**kwargs)
        partial = generate_learned_relations(**kwargs, retention=0.5)
        empty = generate_learned_relations(**kwargs, retention=0)
        for name in ("depth", "anchor", "anchor_value", "target", "target_value"):
            self.assertTrue(torch.equal(getattr(full, name), getattr(partial, name)), name)
        retained = partial.jump_targets >= 0
        self.assertTrue((retained[:, :, 0].sum(dim=1) == 31).all())
        self.assertTrue(torch.equal(partial.jump_targets[retained], full.jump_targets[retained]))
        self.assertTrue(torch.equal(partial.jump_parities[retained], full.jump_parities[retained]))
        self.assertTrue((partial.jump_parities[~retained] == 0).all())
        self.assertFalse(empty.path_intact.any())
        self.assertTrue((empty.jump_targets == -1).all())
        self.assertTrue((empty.jump_parities == 0).all())

    def test_late_horizon_and_labels_do_not_alter_frozen_store(self):
        kwargs = dict(seed=1, batch_size=4, topology="chain", num_nodes=256)
        short = generate_learned_relations(**kwargs, distances=(1,), queries_per_distance=3)
        long = generate_learned_relations(**kwargs, distances=(16, 255), queries_per_distance=15)
        for name in ("jump_targets", "jump_parities", "depth"):
            self.assertTrue(torch.equal(getattr(short, name), getattr(long, name)), name)
        self.assertTrue(long.path_intact.all())
        self.assertEqual(long.jump_targets.dtype, torch.int16)
        self.assertEqual(long.jump_parities.dtype, torch.uint8)
        self.assertTrue((long.jump_targets == 255).any())
        self.assertTrue((long.jump_targets == -1).any())
        self.assertEqual(long.bytes_per_history(), 14 * 256)

    @staticmethod
    def walk(parents, parities, source, distance):
        parity = 0
        for _ in range(distance):
            parent = parents[source]
            if parent < 0:
                return -1, 0
            parity ^= parities[source]
            source = parent
        return source, parity


if __name__ == "__main__":
    unittest.main()
