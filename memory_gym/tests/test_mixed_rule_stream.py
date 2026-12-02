"""Controls for the mixed-rule stream and its held-out targets."""

import math
import unittest

import torch

from memory_gym.tasks.mixed_rule_stream import (
    EXCEPTION_MAGNITUDE,
    FAMILY_NAMES,
    candidate_features,
    generate_mixed_rule_stream,
)


class MixedRuleStreamTests(unittest.TestCase):
    def test_forced_families_share_seeded_inputs_and_coefficients(self):
        episodes = [generate_mixed_rule_stream(71, 8, family=family) for family in range(len(FAMILY_NAMES))]
        reference = episodes[0]
        for family, episode in enumerate(episodes):
            with self.subTest(family=family):
                self.assertTrue(torch.equal(episode.write_x, reference.write_x))
                self.assertTrue(torch.equal(episode.query_x, reference.query_x))
                self.assertTrue(torch.equal(episode.is_exception, reference.is_exception))
                self.assertTrue(torch.equal(episode.theta, reference.theta))
                self.assertTrue((episode.family == family).all())
                torch.testing.assert_close(episode.theta.norm(dim=-1), torch.ones(8))

                features = candidate_features(episode.query_x)[:, :, family]
                expected = (features * episode.theta[:, None]).sum(dim=-1, keepdim=True)
                torch.testing.assert_close(episode.query_y, expected)
                self.assertTrue(torch.equal(episode.to("cpu").theta, episode.theta))

    def test_write_and_query_storage_are_disjoint(self):
        for batch_size in (1, 5):
            with self.subTest(batch_size=batch_size):
                episode = generate_mixed_rule_stream(5, batch_size, num_writes=10, num_queries=7)
                writers = episode.write_x.untyped_storage()
                readers = episode.query_x.untyped_storage()
                self.assertNotEqual(writers.data_ptr(), readers.data_ptr())
                self.assertEqual(writers.nbytes(), episode.write_x.numel() * episode.write_x.element_size())
                self.assertEqual(readers.nbytes(), episode.query_x.numel() * episode.query_x.element_size())

    def test_exact_corruption_is_only_in_observed_writes(self):
        shared = {"seed": 14, "batch_size": 16, "num_writes": 10, "num_queries": 7}
        clean = generate_mixed_rule_stream(**shared, exception_fraction=0.0)
        noisy = generate_mixed_rule_stream(**shared, exception_fraction=0.4)
        self.assertTrue((noisy.is_exception.sum(dim=1) == 4).all())
        self.assertFalse(clean.is_exception.any())
        self.assertTrue(torch.equal(clean.write_x, noisy.write_x))
        self.assertTrue(torch.equal(clean.query_y, noisy.query_y))
        change = (noisy.write_y - clean.write_y).abs().squeeze(-1)
        torch.testing.assert_close(change, EXCEPTION_MAGNITUDE * noisy.is_exception.to(change.dtype))

    def test_candidate_order_and_variance_normalization(self):
        x = torch.tensor([[0.5, 0.0, -0.5, 1.0]])
        expected = torch.tensor([[
            [math.sqrt(3) / 4, 0.0, -math.sqrt(3) / 4, math.sqrt(3) / 2],
            [0.0, 0.0, -0.375, 0.375],
            [math.sqrt(2), 0.0, -math.sqrt(2), 0.0],
        ]])
        torch.testing.assert_close(candidate_features(x), expected, atol=1e-6, rtol=0)
        for family in range(len(FAMILY_NAMES)):
            with self.subTest(family=family):
                episode = generate_mixed_rule_stream(71, 512, family=family)
                self.assertAlmostEqual(episode.query_y.var().item(), 1.0, delta=0.045)


if __name__ == "__main__":
    unittest.main()
