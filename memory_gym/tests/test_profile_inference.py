"""Tests for the corruption profile rule and the full-history inference control."""

import itertools
import unittest

import torch

from memory_gym.experiments.profile_inference import (
    fit_profile_archive,
    optimal_corruption_shifts,
    run_profile_diagnostic,
)
from memory_gym.tasks.mixed_rule_stream import generate_mixed_rule_stream


class ProfileInferenceTests(unittest.TestCase):
    def test_profile_assignment_matches_exhaustive_search(self):
        residuals = torch.tensor([[1.5, -2.4, 0.0, 3.2], [1.1, -0.4, 0.0, 0.3]], dtype=torch.float64)
        choices = torch.tensor(list(itertools.product((-3.0, 0.0, 3.0), repeat=4)), dtype=residuals.dtype)
        for count in (None, 0, 1, 2, 4):
            with self.subTest(count=count):
                choices_for_count = choices if count is None else choices[(choices != 0).sum(-1) == count]
                optimal_sse = (residuals[:, None] - choices_for_count).square().sum(-1).amin(-1)
                shifts = optimal_corruption_shifts(residuals, amplitude=3, count=count)
                torch.testing.assert_close((residuals - shifts).square().sum(-1), optimal_sse)
                if count is not None:
                    self.assertTrue(torch.all((shifts != 0).sum(-1) == count))

    def test_seeded_profile_fits_recover_hidden_masks(self):
        episode = generate_mixed_rule_stream(54000, 8, exception_fraction=0.5, num_queries=48)
        for count in (16, None):
            with self.subTest(count=count):
                fit = fit_profile_archive(episode.write_x, episode.write_y, count=count)
                self.assertTrue(torch.equal(fit.family, episode.family))
                self.assertTrue(torch.equal(fit.shifts != 0, episode.is_exception))

    def test_diagnostic_runs_fixed_and_shifted_corruption_laws(self):
        result = run_profile_diagnostic(torch.device("cpu"), seed_count=1, batch_size=4)
        self.assertEqual(result["raw_archive_bytes_per_history"], 640)
        self.assertEqual(
            [(world["corruption_law"], world["exception_fraction"]) for world in result["worlds"]],
            [("fixed_amplitude", 0.25), ("fixed_amplitude", 0.5), ("variable_amplitude", 0.5)],
        )
        for world in result["worlds"]:
            self.assertEqual(world["histories"], 4)
            self.assertEqual(
                [row["method"] for row in world["rows"]],
                ["huber_archive", "profile_known_count", "profile_unknown_count"],
            )
            for row in world["rows"]:
                self.assertGreaterEqual(row["fresh_mse"], 0)
                self.assertGreaterEqual(row["family_accuracy"], 0)
                self.assertLessEqual(row["family_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
