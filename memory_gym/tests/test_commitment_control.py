"""Check that routing decisions and storage packing preserve the estimator."""

import unittest

import torch

from memory_gym.experiments.mixed_rule_parallel import (
    read_parallel,
    read_parallel_mixture,
    write_packed_parallel,
    write_parallel,
    write_parallel_with_decisions,
)
from memory_gym.experiments.mixed_rule_selection import fit_candidate_rules
from memory_gym.tasks.mixed_rule_stream import generate_mixed_rule_stream


class CommitmentControlTests(unittest.TestCase):
    def setUp(self):
        self.episode = generate_mixed_rule_stream(54000, 6, exception_fraction=0.5)
        self.x, self.y = self.episode.write_x, self.episode.write_y
        self.prefix = 12
        self.fit = fit_candidate_rules(self.x[:, :self.prefix], self.y[:, :self.prefix])

    def test_checkpoint_tags_use_only_the_checkpoint_and_read_final_state(self):
        final, tags = write_parallel_with_decisions(
            self.x, self.y, self.prefix, *self.fit, decision_times=(12, 20, 32),
        )
        ordinary = write_parallel(self.x, self.y, self.prefix, *self.fit)
        torch.testing.assert_close(final.rules, ordinary.rules)
        rows = torch.arange(len(self.x))
        for t, tag in tags.items():
            partial = write_parallel(self.x[:, :t], self.y[:, :t], self.prefix, *self.fit)
            torch.testing.assert_close(tag.long(), partial.score.argmax(-1))
            _, route, rule = read_parallel(final, self.episode.query_x, tag)
            torch.testing.assert_close(rule, ordinary.rules[rows, route])
            self.assertEqual(tag.untyped_storage().nbytes(), len(self.x))
        self.assertEqual(final.bytes_per_history(), 252)

    def test_triangle_packing_preserves_rule_updates_and_hit_records(self):
        dense = write_parallel(self.x, self.y, self.prefix, *self.fit)
        packed = write_packed_parallel(self.x, self.y, self.prefix, *self.fit)
        packed_records = write_packed_parallel(
            self.x, self.y, self.prefix, *self.fit, record_slots=3,
        )
        self.assertEqual(packed.bytes_per_history(), 180)
        self.assertEqual(packed_records.bytes_per_history(), 240)
        self.assertEqual(packed.covariance_triangle.shape, (len(self.x), 3, 10))
        torch.testing.assert_close(dense.rules, packed.rules, rtol=2e-5, atol=1e-6)
        torch.testing.assert_close(dense.score, packed.score, rtol=2e-5, atol=1e-6)
        torch.testing.assert_close(packed.rules, packed_records.rules, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            read_parallel_mixture(packed_records, packed_records.keys), packed_records.values,
        )

    def test_decisions_outside_stream_are_rejected(self):
        with self.assertRaises(ValueError):
            write_parallel_with_decisions(
                self.x, self.y, self.prefix, *self.fit, decision_times=(11,),
            )


if __name__ == "__main__":
    unittest.main()
