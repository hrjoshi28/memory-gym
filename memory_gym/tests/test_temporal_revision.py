"""Regression tests for paired temporal information and state accounting."""

import unittest

import torch

from memory_gym.experiments.temporal_revision import run_temporal_revision
from memory_gym.tasks.temporal_revision import generate_temporal_revision


class TemporalRevisionTests(unittest.TestCase):
    def test_return_has_fresh_keys_and_same_rule_as_initial_a(self):
        episode = generate_temporal_revision(89, 4, phase_writes=16)
        self.assertTrue(torch.equal(episode.first_a.keys, episode.first_c.keys))
        self.assertFalse(torch.equal(episode.first_a.values, episode.first_c.values))
        self.assertFalse(torch.equal(episode.first_a.keys, episode.return_a.keys))

        weights = torch.linalg.lstsq(episode.first_a.keys, episode.first_a.values).solution
        torch.testing.assert_close(episode.return_a.keys @ weights, episode.return_a.values)
        torch.testing.assert_close(episode.query_keys @ weights, episode.query_a)
        self.assertFalse(torch.equal(episode.query_a, episode.query_b))

    def test_same_bag_floor_and_fifo_prior_exposure_control(self):
        results = run_temporal_revision(torch.device("cpu"), seed_count=2, batch_size=4)
        for world in results["worlds"]:
            phase = world["phase_writes"]
            floor = world["empirical_order_invariant_mse_floor"]
            by_name = {row["operator"]: row for row in world["operators"]}
            archive = by_name["archive_ridge"]["order_control"]
            self.assertGreaterEqual(archive["current_mse"] + 1e-5, floor)
            self.assertLess(archive["max_ab_ba_absolute_delta"], 1e-5)
            self.assertEqual(archive["persistent_bytes"], 2 * phase * 20)
            self.assertEqual(archive["persistent_to_raw_ratio"], 1.0)

            fifo = by_name["fifo_ridge_full_phase"]
            self.assertLess(fifo["order_control"]["current_mse"], 0.05)
            self.assertEqual(fifo["order_control"]["persistent_bytes"], phase * 20)
            self.assertEqual(fifo["order_control"]["persistent_to_raw_ratio"], 0.5)
            for t in fifo["reacquisition"]["checkpoints"]:
                self.assertAlmostEqual(t["aba_a_mse"], t["cba_a_mse"], places=8)
                self.assertEqual(t["persistent_bytes"], phase * 20)
            self.assertAlmostEqual(fifo["reacquisition"]["early_0_to_8_auc_gain_per_write"], 0.0, places=8)


if __name__ == "__main__":
    unittest.main()
