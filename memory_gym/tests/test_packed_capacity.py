"""Tests for the physical byte budget and finite-capacity control."""

import unittest

import torch

from memory_gym.experiments.packed_capacity import (
    pack_words,
    run_hidden_support_capacity,
    run_packed_capacity,
    unpack_words,
)


class PackedCapacityTests(unittest.TestCase):
    def test_state_uses_real_bytes_including_padding_and_zero_budget(self):
        words = torch.tensor([0, 255, 256, 65_535], dtype=torch.int32)
        for byte_count in (0, 1, 2):
            with self.subTest(byte_count=byte_count):
                state = pack_words(words, byte_count)
                self.assertEqual(state.dtype, torch.uint8)
                self.assertEqual(state.untyped_storage().nbytes(), words.numel() * byte_count)
                self.assertTrue(torch.equal(unpack_words(state), words % (1 << (8 * byte_count))))

    def test_exact_joint_capacity_at_byte_boundary(self):
        result = run_packed_capacity(torch.device("cpu"), rule_bits=3, exception_bits=6, batch_size=25)
        self.assertEqual(result["novel_queries_per_history"], 4)
        rows = {(row["bytes"], row["stored_rule_bits"]): row for row in result["rows"]}
        self.assertEqual(rows[1, 2]["novel_error"], 3 / 8)
        self.assertEqual(rows[1, 3]["exception_error"], 1 / 12)
        self.assertEqual(rows[1, 2]["joint_success"], 1 / 2)
        self.assertEqual(rows[2, 3]["joint_success"], 1.0)

    def test_hiding_exception_keys_adds_support_bits(self):
        result = run_hidden_support_capacity(torch.device("cpu"))
        clean, two, four = result["worlds"]
        self.assertEqual(clean["minimum_exact_bits"], 8)
        self.assertEqual(two["possible_supports"], 28)
        self.assertEqual(two["minimum_exact_bits"], 13)
        self.assertAlmostEqual(two["rows"][1]["joint_success"], 1 / 28)
        self.assertEqual(four["minimum_exact_bits"], 15)
        self.assertEqual(four["rows"][-1]["joint_success"], 1.0)


if __name__ == "__main__":
    unittest.main()
