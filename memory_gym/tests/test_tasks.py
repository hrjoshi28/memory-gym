"""Thorough unit tests for MemoryGym procedural task generators (M1-M7) and metrics."""

from __future__ import annotations

import math
import unittest

import torch

from memory_gym.core import Episode, MemoryCost
from memory_gym.tasks import (
    compute_pareto_frontier,
    evaluate_episode,
    gaussian_rate_distortion,
    generate_m1_associative,
    generate_m1_shannon_cliff,
    generate_m2_pattern_completion,
    generate_m3_compression,
    generate_m4_latent_world,
    generate_m5_memory_editing,
    generate_m6_compositional,
    generate_m7_temporal,
    generate_m8_rule_shift,
)


def _assert_episodes_equal(tc: unittest.TestCase, ep1: Episode, ep2: Episode) -> None:
    tc.assertTrue(torch.equal(ep1.write_keys, ep2.write_keys))
    tc.assertTrue(torch.equal(ep1.write_values, ep2.write_values))
    tc.assertTrue(torch.equal(ep1.query_keys, ep2.query_keys))
    tc.assertTrue(torch.equal(ep1.query_targets, ep2.query_targets))
    if ep1.query_labels is not None or ep2.query_labels is not None:
        tc.assertIsNotNone(ep1.query_labels)
        tc.assertIsNotNone(ep2.query_labels)
        tc.assertTrue(torch.equal(ep1.query_labels, ep2.query_labels))
    tc.assertEqual(set(ep1.query_masks.keys()), set(ep2.query_masks.keys()))
    for k in ep1.query_masks:
        tc.assertTrue(torch.equal(ep1.query_masks[k], ep2.query_masks[k]))
    if ep1.raw_write_tokens is not None:
        tc.assertTrue(torch.equal(ep1.raw_write_tokens, ep2.raw_write_tokens))
    if ep1.raw_query_tokens is not None:
        tc.assertTrue(torch.equal(ep1.raw_query_tokens, ep2.raw_query_tokens))
    tc.assertAlmostEqual(
        ep1.metadata.source_entropy_bits, ep2.metadata.source_entropy_bits, places=9
    )


class TestTaskGenerators(unittest.TestCase):
    def test_m1_associative_continuous_and_discrete(self) -> None:
        ep_a = generate_m1_associative(
            batch_size=4, num_pairs=12, key_dim=16, value_dim=10, value_bits=8, seed=42
        )
        ep_b = generate_m1_associative(
            batch_size=4, num_pairs=12, key_dim=16, value_dim=10, value_bits=8, seed=42
        )
        ep_c = generate_m1_associative(
            batch_size=4, num_pairs=12, key_dim=16, value_dim=10, value_bits=8, seed=43
        )
        _assert_episodes_equal(self, ep_a, ep_b)
        self.assertFalse(torch.equal(ep_a.write_keys, ep_c.write_keys))
        self.assertFalse(torch.equal(ep_a.write_values, ep_c.write_values))

        self.assertEqual(tuple(ep_a.write_keys.shape), (4, 12, 16))
        self.assertEqual(tuple(ep_a.write_values.shape), (4, 12, 10))
        self.assertEqual(tuple(ep_a.query_keys.shape), (4, 12, 16))
        self.assertEqual(tuple(ep_a.query_targets.shape), (4, 12, 10))
        self.assertEqual(tuple(ep_a.raw_write_tokens.shape), (4, 12, 26))
        self.assertEqual(tuple(ep_a.raw_query_tokens.shape), (4, 12, 26))
        # Verify zero target leakage in raw_query_tokens
        self.assertTrue(torch.all(ep_a.raw_query_tokens[:, :, 16:] == 0.0))
        # Unit-norm keys
        norms = torch.linalg.vector_norm(ep_a.write_keys, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))
        self.assertAlmostEqual(ep_a.metadata.source_entropy_bits, 12 * 8.0, places=6)
        self.assertFalse(ep_a.metadata.is_discrete)

        # Orthogonal keys check
        ep_orth = generate_m1_associative(
            batch_size=2, num_pairs=8, key_dim=16, value_dim=8, orthogonal_keys=True, seed=7
        )
        gram = torch.bmm(ep_orth.write_keys, ep_orth.write_keys.transpose(1, 2))
        eye = torch.eye(8).unsqueeze(0).expand(2, -1, -1)
        self.assertTrue(torch.allclose(gram, eye, atol=1e-5))

        # Discrete mode
        ep_d = generate_m1_associative(
            batch_size=4, num_pairs=10, key_dim=12, value_dim=12, discrete=True, num_classes=8, seed=9
        )
        self.assertTrue(ep_d.metadata.is_discrete)
        self.assertEqual(ep_d.metadata.num_classes, 8)
        self.assertIsNotNone(ep_d.query_labels)
        self.assertEqual(tuple(ep_d.query_labels.shape), (4, 10))
        self.assertAlmostEqual(ep_d.metadata.source_entropy_bits, 10 * math.log2(8), places=6)

    def test_m1_key_correlation_sanity(self) -> None:
        ep_low = generate_m1_associative(
            batch_size=8, num_pairs=24, key_dim=32, value_dim=16, key_correlation=0.0, seed=1
        )
        ep_high = generate_m1_associative(
            batch_size=8, num_pairs=24, key_dim=32, value_dim=16, key_correlation=0.85, seed=1
        )

        def mean_offdiag_cos(keys: torch.Tensor) -> float:
            gram = torch.bmm(keys, keys.transpose(1, 2))
            n = keys.shape[1]
            mask = ~torch.eye(n, dtype=torch.bool).unsqueeze(0).expand(keys.shape[0], -1, -1)
            return float(gram[mask].mean().item())

        low_cos = mean_offdiag_cos(ep_low.write_keys)
        high_cos = mean_offdiag_cos(ep_high.write_keys)
        self.assertLess(abs(low_cos), 0.1)
        self.assertGreater(high_cos, 0.78)
        self.assertLess(high_cos, 0.92)

    def test_m2_pattern_completion(self) -> None:
        ep1 = generate_m2_pattern_completion(
            batch_size=4, num_patterns=10, dim=16, corruption_prob=0.3, noise_std=0.2, seed=5
        )
        ep2 = generate_m2_pattern_completion(
            batch_size=4, num_patterns=10, dim=16, corruption_prob=0.3, noise_std=0.2, seed=5
        )
        ep3 = generate_m2_pattern_completion(
            batch_size=4, num_patterns=10, dim=16, corruption_prob=0.3, noise_std=0.2, seed=6
        )
        _assert_episodes_equal(self, ep1, ep2)
        self.assertFalse(torch.equal(ep1.write_keys, ep3.write_keys))

        self.assertEqual(tuple(ep1.write_keys.shape), (4, 10, 16))
        self.assertTrue(torch.equal(ep1.write_keys, ep1.write_values))
        self.assertFalse(torch.allclose(ep1.query_keys, ep1.query_targets))
        # Zero corruption & zero noise -> query cues equal clean targets
        ep_clean = generate_m2_pattern_completion(
            batch_size=2, num_patterns=6, dim=12, corruption_prob=0.0, noise_std=0.0, seed=5
        )
        self.assertTrue(torch.allclose(ep_clean.query_keys, ep_clean.query_targets, atol=1e-5))

    def test_m3_compression_regimes_and_entropy_ordering(self) -> None:
        regimes = ["periodic", "hierarchical", "markov", "uniform_random"]
        entropies = {}
        for regime in regimes:
            ep1 = generate_m3_compression(
                batch_size=4,
                seq_len=32,
                key_dim=16,
                value_dim=16,
                regime=regime,
                vocab_size=8,
                period=4,
                markov_stay_prob=0.85,
                seed=11,
            )
            ep2 = generate_m3_compression(
                batch_size=4,
                seq_len=32,
                key_dim=16,
                value_dim=16,
                regime=regime,
                vocab_size=8,
                period=4,
                markov_stay_prob=0.85,
                seed=11,
            )
            ep3 = generate_m3_compression(
                batch_size=4,
                seq_len=32,
                key_dim=16,
                value_dim=16,
                regime=regime,
                vocab_size=8,
                period=4,
                markov_stay_prob=0.85,
                seed=12,
            )
            _assert_episodes_equal(self, ep1, ep2)
            self.assertFalse(torch.equal(ep1.query_labels, ep3.query_labels))
            self.assertEqual(tuple(ep1.write_keys.shape), (4, 32, 16))
            self.assertEqual(tuple(ep1.query_labels.shape), (4, 32))
            self.assertTrue(ep1.metadata.is_discrete)
            self.assertEqual(ep1.metadata.num_classes, 8)
            entropies[regime] = ep1.metadata.source_entropy_bits

        # Strict entropy ordering for long sequences: periodic < hierarchical < markov < uniform_random
        self.assertLess(entropies["periodic"], entropies["markov"])
        self.assertLess(entropies["markov"], entropies["uniform_random"])
        self.assertAlmostEqual(entropies["periodic"], 4 * math.log2(8), places=6)
        self.assertAlmostEqual(entropies["uniform_random"], 32 * math.log2(8), places=6)
        self.assertAlmostEqual(entropies["hierarchical"], (32 // 4) * math.log2(4), places=6)

        # Verify periodic sequence actually repeats with given period
        ep_per = generate_m3_compression(
            batch_size=2, seq_len=16, regime="periodic", period=4, seed=3
        )
        self.assertTrue(torch.equal(ep_per.query_labels[:, :4], ep_per.query_labels[:, 4:8]))
        self.assertTrue(torch.equal(ep_per.query_labels[:, :4], ep_per.query_labels[:, 12:16]))

    def test_m4_latent_world_all_worlds_and_masks(self) -> None:
        worlds = ["linear", "low_rank", "polynomial", "periodic", "linear_with_exceptions"]
        for world in worlds:
            exc_frac = 0.25 if world == "linear_with_exceptions" else 0.0
            ep1 = generate_m4_latent_world(
                batch_size=4,
                num_train=20,
                num_test_id=8,
                num_test_ood=8,
                key_dim=10,
                value_dim=6,
                world=world,
                exception_frac=exc_frac,
                seed=21,
            )
            ep2 = generate_m4_latent_world(
                batch_size=4,
                num_train=20,
                num_test_id=8,
                num_test_ood=8,
                key_dim=10,
                value_dim=6,
                world=world,
                exception_frac=exc_frac,
                seed=21,
            )
            ep3 = generate_m4_latent_world(
                batch_size=4,
                num_train=20,
                num_test_id=8,
                num_test_ood=8,
                key_dim=10,
                value_dim=6,
                world=world,
                exception_frac=exc_frac,
                seed=22,
            )
            _assert_episodes_equal(self, ep1, ep2)
            self.assertFalse(torch.equal(ep1.write_values, ep3.write_values))

            self.assertEqual(tuple(ep1.write_keys.shape), (4, 20, 10))
            self.assertEqual(tuple(ep1.query_keys.shape), (4, 36, 10))
            self.assertEqual(tuple(ep1.query_targets.shape), (4, 36, 6))

            expected_masks = {"seen_structural", "seen_exception", "unseen_id", "unseen_ood"}
            self.assertEqual(set(ep1.query_masks.keys()), expected_masks)

            # Masks must partition all queries cleanly (disjoint and complete)
            total_coverage = sum(m.to(torch.int32) for m in ep1.query_masks.values())
            self.assertTrue(torch.all(total_coverage == 1))
            self.assertEqual(int(ep1.query_masks["unseen_id"].sum().item()), 4 * 8)
            self.assertEqual(int(ep1.query_masks["unseen_ood"].sum().item()), 4 * 8)
            if exc_frac > 0:
                self.assertEqual(int(ep1.query_masks["seen_exception"].sum().item()), 4 * 5)
                self.assertEqual(int(ep1.query_masks["seen_structural"].sum().item()), 4 * 15)
            else:
                self.assertEqual(int(ep1.query_masks["seen_exception"].sum().item()), 0)
                self.assertEqual(int(ep1.query_masks["seen_structural"].sum().item()), 4 * 20)

    def test_m5_memory_editing(self) -> None:
        ep1 = generate_m5_memory_editing(
            batch_size=4, num_keys=16, num_edits=5, key_dim=12, value_dim=12, seed=30
        )
        ep2 = generate_m5_memory_editing(
            batch_size=4, num_keys=16, num_edits=5, key_dim=12, value_dim=12, seed=30
        )
        ep3 = generate_m5_memory_editing(
            batch_size=4, num_keys=16, num_edits=5, key_dim=12, value_dim=12, seed=31
        )
        _assert_episodes_equal(self, ep1, ep2)
        self.assertFalse(torch.equal(ep1.write_values, ep3.write_values))

        self.assertEqual(tuple(ep1.write_keys.shape), (4, 21, 12))
        self.assertEqual(tuple(ep1.query_keys.shape), (4, 16, 12))
        self.assertEqual(set(ep1.query_masks.keys()), {"edited", "untouched"})
        edited = ep1.query_masks["edited"]
        untouched = ep1.query_masks["untouched"]
        self.assertTrue(torch.equal(edited, ~untouched))
        self.assertTrue(torch.all(edited.sum(dim=1) == 5))
        self.assertTrue(torch.all(untouched.sum(dim=1) == 11))

    def test_m6_compositional(self) -> None:
        ep1 = generate_m6_compositional(batch_size=3, num_chains=5, key_dim=12, value_dim=12, seed=17)
        ep2 = generate_m6_compositional(batch_size=3, num_chains=5, key_dim=12, value_dim=12, seed=17)
        ep3 = generate_m6_compositional(batch_size=3, num_chains=5, key_dim=12, value_dim=12, seed=18)
        _assert_episodes_equal(self, ep1, ep2)
        self.assertFalse(torch.equal(ep1.write_keys, ep3.write_keys))

        self.assertEqual(tuple(ep1.write_keys.shape), (3, 10, 12))
        self.assertEqual(tuple(ep1.query_keys.shape), (3, 15, 12))
        self.assertEqual(set(ep1.query_masks.keys()), {"one_hop", "two_hop"})
        self.assertEqual(int(ep1.query_masks["one_hop"].sum().item()), 3 * 10)
        self.assertEqual(int(ep1.query_masks["two_hop"].sum().item()), 3 * 5)
        self.assertTrue(torch.equal(ep1.query_masks["one_hop"], ~ep1.query_masks["two_hop"]))

        with self.assertRaises(ValueError):
            generate_m6_compositional(key_dim=8, value_dim=12)

    def test_m7_temporal(self) -> None:
        for num_distractors in (0, 24):
            ep1 = generate_m7_temporal(
                batch_size=4,
                num_targets=9,
                num_distractors=num_distractors,
                key_dim=12,
                value_dim=12,
                seed=50,
            )
            ep2 = generate_m7_temporal(
                batch_size=4,
                num_targets=9,
                num_distractors=num_distractors,
                key_dim=12,
                value_dim=12,
                seed=50,
            )
            ep3 = generate_m7_temporal(
                batch_size=4,
                num_targets=9,
                num_distractors=num_distractors,
                key_dim=12,
                value_dim=12,
                seed=51,
            )
            _assert_episodes_equal(self, ep1, ep2)
            self.assertFalse(torch.equal(ep1.write_keys, ep3.write_keys))
            self.assertEqual(tuple(ep1.write_keys.shape), (4, 9 + num_distractors, 12))
            self.assertEqual(tuple(ep1.query_keys.shape), (4, 9, 12))
            self.assertEqual(set(ep1.query_masks.keys()), {"early", "mid", "recent"})
            # Partition check
            cov = (
                ep1.query_masks["early"].int()
                + ep1.query_masks["mid"].int()
                + ep1.query_masks["recent"].int()
            )
            self.assertTrue(torch.all(cov == 1))
            for k in ("early", "mid", "recent"):
                self.assertGreater(int(ep1.query_masks[k].sum().item()), 0)


class TestMetricsAndInfoTheory(unittest.TestCase):
    def test_evaluate_episode_continuous_exact_vs_noise(self) -> None:
        ep = generate_m1_associative(
            batch_size=8, num_pairs=16, key_dim=16, value_dim=16, value_bits=8, discrete=False, seed=0
        )
        cost = MemoryCost(state_floats=256, bits_per_float=32, write_flops=1000, read_flops=500)

        # Exact recovery
        exact_metrics = evaluate_episode(ep.query_targets.clone(), ep, cost)
        self.assertAlmostEqual(exact_metrics["mse"], 0.0, places=7)
        self.assertAlmostEqual(exact_metrics["recall_acc"], 1.0, places=6)
        self.assertGreaterEqual(exact_metrics["recoverable_bits"], 0.0)
        self.assertLessEqual(
            exact_metrics["recoverable_bits"], ep.metadata.source_entropy_bits + 1e-6
        )
        self.assertAlmostEqual(
            exact_metrics["recoverable_bits"], ep.metadata.source_entropy_bits, places=5
        )
        self.assertGreater(exact_metrics["eta_memory"], 0.0)

        # Random independent noise predictions -> near-zero recoverable bits
        gen = torch.Generator().manual_seed(999)
        noise_preds = torch.randn(ep.query_targets.shape, generator=gen) / math.sqrt(16)
        noise_metrics = evaluate_episode(noise_preds, ep, cost)
        self.assertGreaterEqual(noise_metrics["recoverable_bits"], 0.0)
        self.assertLessEqual(
            noise_metrics["recoverable_bits"], ep.metadata.source_entropy_bits + 1e-6
        )
        self.assertLess(noise_metrics["recoverable_bits"], 1.0)
        self.assertGreaterEqual(noise_metrics["eta_memory"], 0.0)

        # Zero prediction (mean baseline) -> exactly 0 recoverable bits
        zero_metrics = evaluate_episode(torch.zeros_like(ep.query_targets), ep, cost)
        self.assertAlmostEqual(zero_metrics["recoverable_bits"], 0.0, places=6)

    def test_evaluate_episode_discrete_exact_vs_noise_and_masks(self) -> None:
        ep = generate_m3_compression(
            batch_size=8, seq_len=32, key_dim=16, value_dim=16, regime="markov", vocab_size=8, seed=4
        )
        cost = MemoryCost(state_floats=256, bits_per_float=32, write_flops=2000, read_flops=1000)

        exact = evaluate_episode(ep.query_targets.clone(), ep, cost)
        self.assertAlmostEqual(exact["recall_acc"], 1.0, places=6)
        self.assertAlmostEqual(exact["recoverable_bits"], ep.metadata.source_entropy_bits, places=5)
        self.assertAlmostEqual(exact["info_retention_ratio"], 1.0, places=5)

        gen = torch.Generator().manual_seed(1234)
        noise = torch.randn(ep.query_targets.shape, generator=gen)
        noisy = evaluate_episode(noise, ep, cost)
        self.assertGreaterEqual(noisy["recoverable_bits"], 0.0)
        self.assertLess(noisy["recoverable_bits"], 0.25 * ep.metadata.source_entropy_bits)

        # Verify mask sub-metrics are emitted on M5
        ep_m5 = generate_m5_memory_editing(batch_size=4, num_keys=12, num_edits=4, seed=2)
        m5_metrics = evaluate_episode(ep_m5.query_targets.clone(), ep_m5, cost)
        for prefix in ("edited", "untouched"):
            for suffix in ("mse", "l2", "cosine", "acc"):
                self.assertIn(f"{prefix}_{suffix}", m5_metrics)
            self.assertAlmostEqual(m5_metrics[f"{prefix}_acc"], 1.0, places=6)

    def test_gaussian_rate_distortion(self) -> None:
        curve = gaussian_rate_distortion(variance=1.0, dim=4, distortions=[2.0, 1.0, 0.5, 0.25])
        self.assertEqual(len(curve), 4)
        self.assertAlmostEqual(curve[0]["rate_bits"], 0.0, places=6)
        self.assertAlmostEqual(curve[1]["rate_bits"], 0.0, places=6)
        self.assertAlmostEqual(curve[2]["rate_bits"], 2.0, places=6)  # (4/2) * log2(2) = 2
        self.assertAlmostEqual(curve[3]["rate_bits"], 4.0, places=6)  # (4/2) * log2(4) = 4
        # Monotonically non-increasing in distortion
        rates = [pt["rate_bits"] for pt in curve]
        self.assertEqual(rates, sorted(rates))

    def test_compute_pareto_frontier(self) -> None:
        points = [
            {"name": "A", "state_bytes": 100, "recoverable_bits": 10},  # optimal
            {"name": "B", "state_bytes": 200, "recoverable_bits": 8},   # dominated by A
            {"name": "C", "state_bytes": 200, "recoverable_bits": 25},  # optimal
            {"name": "D", "state_bytes": 300, "recoverable_bits": 25},  # dominated by C
            {"name": "E", "state_bytes": 400, "recoverable_bits": 40},  # optimal
        ]
        frontier = compute_pareto_frontier(
            points, x_key="state_bytes", y_key="recoverable_bits", minimize_x=True, maximize_y=True
        )
        names = [p["name"] for p in frontier]
        self.assertEqual(names, ["A", "C", "E"])

        # Minimize both x and y (e.g. state_bytes vs unseen_ood_mse)
        pts_err = [
            {"name": "small_bad", "state_bytes": 64, "mse": 0.5},
            {"name": "med_good", "state_bytes": 128, "mse": 0.05},
            {"name": "big_worse", "state_bytes": 512, "mse": 0.1},
        ]
        f_err = compute_pareto_frontier(
            pts_err, x_key="state_bytes", y_key="mse", minimize_x=True, maximize_y=False
        )
        self.assertEqual([p["name"] for p in f_err], ["small_bad", "med_good"])

    def test_scale_invariant_mi_vs_uncalibrated_rd(self) -> None:
        """3x-scaled continuous predictions have RD = 0 bits (MSE > Var) but MI = full entropy."""
        ep = generate_m1_associative(
            batch_size=8, num_pairs=16, key_dim=16, value_dim=16, value_bits=16, discrete=False, seed=7
        )
        cost = MemoryCost(state_floats=256, bits_per_float=32, write_flops=1000, read_flops=500)
        scaled_preds = 3.0 * ep.query_targets
        m = evaluate_episode(scaled_preds, ep, cost)
        self.assertIn("recoverable_bits_rd", m)
        self.assertIn("recoverable_bits_mi", m)
        self.assertIn("eta_memory_rd", m)
        self.assertIn("eta_memory_mi", m)
        self.assertAlmostEqual(m["recoverable_bits_rd"], 0.0, places=5)
        self.assertAlmostEqual(m["recoverable_bits_mi"], ep.metadata.source_entropy_bits, places=4)
        self.assertAlmostEqual(m["recoverable_bits"], m["recoverable_bits_mi"], places=6)
        self.assertGreater(m["eta_memory_mi"], 0.0)
        self.assertAlmostEqual(m["eta_memory_rd"], 0.0, places=6)

    def test_m1_shannon_cliff_exact_discrete_entropy_both_modes(self) -> None:
        cost = MemoryCost(state_floats=128, bits_per_float=8, write_flops=500, read_flops=500)
        for vbits in (4, 8, 16):
            ep1 = generate_m1_shannon_cliff(
                batch_size=4, num_pairs=16, key_dim=12, value_dim=8, value_bits=vbits, seed=19
            )
            ep2 = generate_m1_shannon_cliff(
                batch_size=4, num_pairs=16, key_dim=12, value_dim=8, value_bits=vbits, seed=19
            )
            _assert_episodes_equal(self, ep1, ep2)
            self.assertTrue(ep1.metadata.is_discrete)
            self.assertTrue(ep1.metadata.extra.get("source_is_exact_entropy", False))
            self.assertAlmostEqual(ep1.metadata.source_entropy_bits, 16.0 * vbits, places=6)

            exact = evaluate_episode(ep1.query_targets.clone(), ep1, cost)
            self.assertAlmostEqual(exact["recall_acc"], 1.0, places=6)
            self.assertAlmostEqual(exact["recoverable_bits"], 16.0 * vbits, places=4)
            self.assertAlmostEqual(exact["recoverable_bits_rd"], exact["recoverable_bits_mi"], places=5)

            noise = torch.randn(ep1.query_targets.shape, generator=torch.Generator().manual_seed(88))
            noisy = evaluate_episode(noise, ep1, cost)
            self.assertGreaterEqual(noisy["recoverable_bits"], 0.0)
            self.assertLess(noisy["recoverable_bits"], 0.2 * ep1.metadata.source_entropy_bits)

    def test_m3_honest_autoregressive_keys_and_future_extrap(self) -> None:
        ep_per = generate_m3_compression(
            batch_size=4,
            seq_len=32,
            key_dim=16,
            value_dim=16,
            regime="periodic",
            vocab_size=8,
            period=4,
            include_future_extrap=True,
            extrap_steps=8,
            seed=5,
        )
        ep_uni = generate_m3_compression(
            batch_size=4,
            seq_len=32,
            key_dim=16,
            value_dim=16,
            regime="uniform_random",
            vocab_size=8,
            period=4,
            include_future_extrap=True,
            extrap_steps=8,
            seed=5,
        )
        # Keys depend on symbol history (not fixed positional Fourier harmonics),
        # so two distinct regimes must NOT have identical keys!
        self.assertFalse(torch.allclose(ep_per.write_keys, ep_uni.write_keys))
        self.assertEqual(set(ep_per.query_masks.keys()), {"seen", "future_extrap"})
        self.assertEqual(int(ep_per.query_masks["seen"].sum().item()), 4 * 32)
        self.assertEqual(int(ep_per.query_masks["future_extrap"].sum().item()), 4 * 8)

        cost = MemoryCost(state_floats=256, bits_per_float=32, write_flops=1000, read_flops=500)
        m = evaluate_episode(ep_per.query_targets.clone(), ep_per, cost)
        self.assertIn("ib_history_bits", m)
        self.assertIn("ib_predictive_bits", m)
        self.assertIn("ib_compression_ratio", m)
        self.assertGreater(m["ib_predictive_bits"], 0.0)

    def test_m5_timestamped_control_and_zero_leakage(self) -> None:
        ep_plain = generate_m5_memory_editing(
            batch_size=3, num_keys=8, num_edits=3, key_dim=10, value_dim=10, include_timestamps=False, seed=4
        )
        ep_ts = generate_m5_memory_editing(
            batch_size=3, num_keys=8, num_edits=3, key_dim=10, value_dim=10, include_timestamps=True, seed=4
        )
        self.assertEqual(ep_ts.raw_write_tokens.shape[-1], ep_plain.raw_write_tokens.shape[-1] + 1)
        self.assertEqual(ep_ts.raw_query_tokens.shape[-1], ep_plain.raw_query_tokens.shape[-1] + 1)
        # Timestamps monotonically increase in (0, 1] for writes and equal 1.0 for queries
        w_ts = ep_ts.raw_write_tokens[:, :, -1]
        q_ts = ep_ts.raw_query_tokens[:, :, -1]
        self.assertTrue(torch.all(w_ts[:, 1:] > w_ts[:, :-1]))
        self.assertTrue(torch.allclose(q_ts, torch.ones_like(q_ts)))
        # Target slot in raw_query_tokens remains zero (no leakage)
        self.assertTrue(torch.all(ep_ts.raw_query_tokens[:, :, 10:20] == 0.0))

    def test_m8_rule_shift_and_information_bottleneck_metrics(self) -> None:
        cost = MemoryCost(state_floats=128, bits_per_float=32, write_flops=1000, read_flops=500)
        for world in ("linear", "polynomial"):
            ep1 = generate_m8_rule_shift(
                batch_size=4,
                num_phase1=20,
                num_phase2=20,
                num_test_id=8,
                num_test_ood=8,
                key_dim=8,
                value_dim=8,
                world=world,
                seed=77,
            )
            ep2 = generate_m8_rule_shift(
                batch_size=4,
                num_phase1=20,
                num_phase2=20,
                num_test_id=8,
                num_test_ood=8,
                key_dim=8,
                value_dim=8,
                world=world,
                seed=77,
            )
            _assert_episodes_equal(self, ep1, ep2)
            self.assertEqual(tuple(ep1.write_keys.shape), (4, 40, 8))
            self.assertEqual(tuple(ep1.query_keys.shape), (4, 36, 8))
            self.assertEqual(set(ep1.query_masks.keys()), {"seen_phase2", "new_rule_id", "new_rule_ood"})
            self.assertIn("old_rule_targets", ep1.metadata.extra)

            # Perfect adaptation to new rule -> high rule_adaptation_ratio & positive IB predictive bits
            m_new = evaluate_episode(ep1.query_targets.clone(), ep1, cost)
            self.assertIn("stale_rule_mse", m_new)
            self.assertIn("rule_adaptation_ratio", m_new)
            self.assertIn("ib_history_bits", m_new)
            self.assertIn("ib_predictive_bits", m_new)
            self.assertIn("ib_compression_ratio", m_new)
            self.assertGreater(m_new["stale_rule_mse"], 0.05)
            self.assertGreater(m_new["rule_adaptation_ratio"], 100.0)
            self.assertGreater(m_new["ib_predictive_bits"], 0.0)

            # Predicting old rule -> stale_rule_mse == 0, low rule_adaptation_ratio
            m_old = evaluate_episode(ep1.metadata.extra["old_rule_targets"].clone(), ep1, cost)
            self.assertAlmostEqual(m_old["stale_rule_mse"], 0.0, places=6)
            self.assertLess(m_old["rule_adaptation_ratio"], 1e-4)


if __name__ == "__main__":
    unittest.main()
