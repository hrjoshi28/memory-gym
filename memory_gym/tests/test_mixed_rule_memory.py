"""Check frozen-state accounting and equivalence of the streaming rule updates."""

import unittest

import torch

from memory_gym.experiments.mixed_rule_memory import exact_hit_read, write_compiled
from memory_gym.experiments.mixed_rule_parallel import write_parallel
from memory_gym.experiments.mixed_rule_selection import fit_candidate_rules
from memory_gym.experiments.structure_discovery import _mixture_population_mse, _population_terms
from memory_gym.tasks.mixed_rule_stream import generate_mixed_rule_stream


class MixedRuleMemoryTests(unittest.TestCase):
    def test_deferred_updates_match_fixed_family_tracks_under_byte_cap(self):
        episode = generate_mixed_rule_stream(41290, 4)
        x, y = episode.write_x, episode.write_y
        prefix = 12
        coefficients, evidence = fit_candidate_rules(x[:, :prefix], y[:, :prefix])
        parallel = write_parallel(x, y, prefix, coefficients, evidence)
        self.assertEqual(parallel.bytes_per_history(), 252)

        for family in range(3):
            route = torch.full((len(x),), family)
            compiled = write_compiled(x, y, route, coefficients, prefix)
            self.assertEqual(compiled.bytes_per_history(), 241)
            self.assertEqual(compiled.family.dtype, torch.uint8)
            torch.testing.assert_close(compiled.rule, parallel.rules[:, family])
            torch.testing.assert_close(compiled.inverse_covariance, parallel.inverse_covariance[:, family])

    def test_one_hot_mixture_matches_single_family_population_error(self):
        theta = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        true = torch.tensor([0, 1])
        picked = torch.tensor([2, 0])
        coefficients = theta * 0.5
        weighted_rules = torch.zeros(2, 3, 4)
        weighted_rules[torch.arange(2), picked] = coefficients
        route_error, fitting_error = _population_terms(theta, true, picked, coefficients)
        torch.testing.assert_close(
            _mixture_population_mse(theta, true, weighted_rules), route_error + fitting_error,
        )

    def test_exact_key_reader_uses_stored_values_and_default_on_misses(self):
        keys = torch.tensor([[[2.0], [3.0]]])
        values = torch.tensor([[[5.0], [7.0]]])
        queries = torch.tensor([[[3.0], [2.0], [4.0]]])
        default = torch.tensor([[[11.0], [13.0], [17.0]]])
        torch.testing.assert_close(
            exact_hit_read(keys, values, queries, default), torch.tensor([[[7.0], [5.0], [17.0]]]),
        )


if __name__ == "__main__":
    unittest.main()
