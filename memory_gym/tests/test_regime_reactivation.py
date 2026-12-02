"""Comprehensive regression and audit tests for the Regime Reactivation Study."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import torch

from memory_gym.experiments.regime_reactivation import (
    generate_tradeoff_svg,
    run_regime_reactivation,
)
from memory_gym.operators.regime_bank import (
    CRPBOCPDOraclePolicy,
    ChangeDetectResetPolicy,
    DormantBankPolicy,
    ForgettingRidgePolicy,
    LearnedBankRouter,
    ROUTER_NUM_FEATURES,
    SlidingWindowRidgePolicy,
    SubspaceDormantBankPolicy,
    state_storage_bytes,
)
from memory_gym.tasks.regime_reactivation import (
    generate_multi_regime_eviction,
    generate_regime_reactivation,
)


class RegimeReactivationTaskTests(unittest.TestCase):
    def test_seed_determinism_and_no_global_rng_mutation(self):
        torch.manual_seed(12345)
        before_state = torch.get_rng_state().clone()
        b1 = generate_regime_reactivation(42, 8, snr_delta_over_sigma=1.0)
        after_state = torch.get_rng_state().clone()
        self.assertTrue(torch.equal(before_state, after_state))

        b2 = generate_regime_reactivation(42, 8, snr_delta_over_sigma=1.0)
        self.assertTrue(torch.equal(b1.aba.keys, b2.aba.keys))
        self.assertTrue(torch.equal(b1.aba.values, b2.aba.values))
        self.assertTrue(torch.equal(b1.cba.values, b2.cba.values))
        self.assertTrue(torch.equal(b1.abd.values, b2.abd.values))
        self.assertTrue(torch.equal(b1.no_switch.values, b2.no_switch.values))
        self.assertTrue(torch.equal(b1.aba.transition_1, b2.aba.transition_1))
        self.assertTrue(torch.equal(b1.aba.transition_2, b2.aba.transition_2))

        b3 = generate_regime_reactivation(43, 8, snr_delta_over_sigma=1.0)
        self.assertFalse(torch.equal(b1.aba.keys, b3.aba.keys))

    def test_unit_norms_orthogonality_and_exact_delta_across_snrs(self):
        noise_std = 0.35
        for snr in (0.5, 1.0, 2.0):
            batch = generate_regime_reactivation(
                101,
                16,
                key_dim=8,
                noise_std=noise_std,
                snr_delta_over_sigma=snr,
            )
            expected_delta = snr * noise_std
            self.assertAlmostEqual(batch.delta, expected_delta, places=7)

            for rule in (batch.aba.rule_a, batch.aba.rule_b, batch.aba.rule_c, batch.aba.rule_d):
                norms = torch.linalg.vector_norm(rule, dim=-1)
                torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-6, rtol=1e-6)

            # A, B, C mutually orthonormal; D orthogonal to B and C (d=8 >= 4)
            zeros = torch.zeros(16)
            torch.testing.assert_close((batch.aba.rule_a * batch.aba.rule_b).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.aba.rule_a * batch.aba.rule_c).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.aba.rule_b * batch.aba.rule_c).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.aba.rule_d * batch.aba.rule_b).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.aba.rule_d * batch.aba.rule_c).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)

            # Exact Euclidean separation ||theta_D - theta_A||_2 = delta
            dists = torch.linalg.vector_norm(batch.aba.rule_d - batch.aba.rule_a, dim=-1)
            torch.testing.assert_close(
                dists,
                torch.full_like(dists, expected_delta),
                atol=1e-6,
                rtol=1e-6,
            )

    def test_exact_paired_record_sharing_and_hidden_varying_transitions(self):
        batch = generate_regime_reactivation(
            77,
            24,
            key_dim=8,
            noise_std=0.35,
            snr_delta_over_sigma=1.0,
            phase1_range=(20, 36),
            phase2_range=(20, 36),
            phase3_len=24,
        )
        # Transition times genuinely vary across histories
        self.assertGreater(len(torch.unique(batch.aba.transition_1)), 1)
        self.assertGreater(len(torch.unique(batch.aba.transition_2)), 1)
        self.assertTrue(((batch.aba.transition_1 >= 20) & (batch.aba.transition_1 <= 36)).all())
        p2_lens = batch.aba.transition_2 - batch.aba.transition_1
        self.assertTrue(((p2_lens >= 20) & (p2_lens <= 36)).all())
        self.assertTrue(torch.equal(batch.aba.total_len, batch.aba.transition_2 + 24))

        # Shared keys across all four conditions
        self.assertTrue(torch.equal(batch.aba.keys, batch.cba.keys))
        self.assertTrue(torch.equal(batch.aba.keys, batch.abd.keys))
        self.assertTrue(torch.equal(batch.aba.keys, batch.no_switch.keys))

        # Exact record sharing between aba and cba on Phase 2 and Phase 3
        p1_mask = batch.aba.phase_ids == 0
        p2_mask = batch.aba.phase_ids == 1
        p3_mask = batch.aba.phase_ids == 2
        p23_mask = p2_mask | p3_mask
        p12_mask = p1_mask | p2_mask

        self.assertTrue(torch.equal(batch.aba.values[p23_mask], batch.cba.values[p23_mask]))
        self.assertFalse(torch.equal(batch.aba.values[p1_mask], batch.cba.values[p1_mask]))

        # Exact record sharing between aba and abd on Phase 1 and Phase 2
        self.assertTrue(torch.equal(batch.aba.values[p12_mask], batch.abd.values[p12_mask]))
        self.assertFalse(torch.equal(batch.aba.values[p3_mask], batch.abd.values[p3_mask]))

        # Padded steps are strictly zeroed
        padded = ~batch.aba.valid_mask
        if padded.any():
            self.assertTrue((batch.aba.keys[padded] == 0).all())
            self.assertTrue((batch.aba.values[padded] == 0).all())
            self.assertTrue((batch.aba.phase_ids[padded] == -1).all())

        # No-switch condition uses rule A throughout all valid steps
        valid_rules = batch.no_switch.true_rules[batch.no_switch.valid_mask]
        expected_a = (
            batch.no_switch.rule_a.unsqueeze(1)
            .expand_as(batch.no_switch.true_rules)[batch.no_switch.valid_mask]
        )
        torch.testing.assert_close(valid_rules, expected_a, atol=1e-6, rtol=1e-6)

    def test_multi_regime_subspace_rank_and_pairing(self):
        # Shared low-rank subspace (r=3 in d=8) across M in {2, 4, 6}
        for num_regimes in (2, 4, 6):
            batch = generate_multi_regime_eviction(
                seed=55 + num_regimes,
                batch_size=6,
                num_prior_regimes=num_regimes,
                key_dim=8,
                subspace_rank=3,
                phase_len=16,
                return_len=12,
            )
            self.assertIsNotNone(batch.subspace_basis)
            assert batch.subspace_basis is not None
            self.assertEqual(batch.subspace_basis.shape, (6, 8, 3))

            # Basis columns are orthonormal
            gram = batch.subspace_basis.transpose(1, 2) @ batch.subspace_basis
            eye = torch.eye(3).unsqueeze(0).expand(6, -1, -1)
            torch.testing.assert_close(gram, eye, atol=1e-5, rtol=1e-5)

            # All rules and control rule lie in col(U) and have exact unit norm
            norms = torch.linalg.vector_norm(batch.rules, dim=-1)
            torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)
            # Project rules onto U U^T and confirm zero residual
            u_ut = batch.subspace_basis @ batch.subspace_basis.transpose(1, 2)
            projected_rules = batch.rules @ u_ut
            torch.testing.assert_close(projected_rules, batch.rules, atol=1e-5, rtol=1e-5)
            projected_ctrl = (u_ut @ batch.control_rule.unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(projected_ctrl, batch.control_rule, atol=1e-5, rtol=1e-5)

            # Exact numerical rank min(M, r) per history
            expected_rank = min(num_regimes, 3)
            for idx in range(6):
                rank = int(torch.linalg.matrix_rank(batch.rules[idx], atol=1e-4).item())
                self.assertEqual(rank, expected_rank)

            # Pairing: control replaces ONLY Phase 0
            p0 = batch.return_stream.phase_ids == 0
            after_p0 = ~p0
            self.assertTrue(
                torch.equal(
                    batch.return_stream.values[after_p0],
                    batch.control_stream.values[after_p0],
                )
            )
            self.assertFalse(
                torch.equal(
                    batch.return_stream.values[p0],
                    batch.control_stream.values[p0],
                )
            )

        # Independent full-rank control (subspace_rank=None)
        indep = generate_multi_regime_eviction(
            seed=99,
            batch_size=4,
            num_prior_regimes=6,
            key_dim=8,
            subspace_rank=None,
            phase_len=12,
            return_len=12,
        )
        self.assertIsNone(indep.subspace_basis)
        for idx in range(4):
            rank = int(torch.linalg.matrix_rank(indep.rules[idx], atol=1e-4).item())
            self.assertEqual(rank, 6)


def _phase3_window_mse(
    preds: torch.Tensor,
    clean_values: torch.Tensor,
    transition_2: torch.Tensor,
    start_offset: int,
    end_offset: int,
) -> torch.Tensor:
    """Compute per-history mean squared clean error over Phase 3 steps [start_offset, end_offset)."""
    B, T, _ = preds.shape
    t_grid = torch.arange(T, device=preds.device).unsqueeze(0)
    rel = t_grid - transition_2.unsqueeze(1)
    mask = (rel >= start_offset) & (rel < end_offset)
    sq_err = (preds - clean_values).squeeze(-1).square()
    return (sq_err * mask.to(sq_err.dtype)).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1).to(sq_err.dtype)


class RegimeReactivationPolicyTests(unittest.TestCase):
    def _all_policies(self, key_dim: int = 8):
        return [
            ForgettingRidgePolicy(key_dim, forgetting=0.90, packed_cov=True),
            SlidingWindowRidgePolicy(key_dim, max_slots=12, ridge=1e-1),
            ChangeDetectResetPolicy(key_dim, noise_std=0.35, packed_cov=True),
            DormantBankPolicy(key_dim, num_slots=2, mode="prior_shrinkage", packed_cov=True),
            DormantBankPolicy(key_dim, num_slots=2, mode="hard_switch", packed_cov=True),
            DormantBankPolicy(key_dim, num_slots=2, mode="prior_shrinkage", cov_mode="diag"),
            SubspaceDormantBankPolicy(key_dim, subspace_rank=3, num_slots=5, packed_cov=True),
            CRPBOCPDOraclePolicy(key_dim, noise_std=0.35, max_hypotheses=8),
        ]

    def test_zero_label_leakage_across_all_policies(self):
        batch = generate_regime_reactivation(
            seed=11,
            batch_size=4,
            key_dim=8,
            noise_std=0.35,
            phase1_range=(12, 16),
            phase2_range=(12, 16),
            phase3_len=12,
        )
        stream = batch.aba
        B, T, _ = stream.values.shape
        # Pick several target steps across all 3 phases to corrupt y_t and verify y_hat_{<=t} is bitwise identical
        probe_steps = [0, 5, int(stream.transition_1.min().item()), int(stream.transition_2.min().item()), T - 1]
        for policy in self._all_policies(key_dim=8):
            base = policy.run_stream(stream)
            self.assertTrue(torch.isfinite(base.predictions).all())
            for t_corrupt in probe_steps:
                mod_values = stream.values.clone()
                mod_values[:, t_corrupt, :] = mod_values[:, t_corrupt, :] + 1234.5
                mod_stream = replace(stream, values=mod_values)
                mod = policy.run_stream(mod_stream)
                # Strict prequential causality: predictions at steps <= t_corrupt MUST NOT depend on y_{t_corrupt}
                self.assertTrue(
                    torch.equal(base.predictions[:, : t_corrupt + 1], mod.predictions[:, : t_corrupt + 1]),
                    msg=f"Label leakage detected in {policy.__class__.__name__} at step t={t_corrupt}",
                )

    def test_physical_byte_accounting_monotonicity_and_packing(self):
        key_dim = 8
        batch_size = 4
        batch = generate_regime_reactivation(
            seed=19,
            batch_size=batch_size,
            key_dim=key_dim,
            phase1_range=(10, 12),
            phase2_range=(10, 12),
            phase3_len=8,
        )

        # Every policy reports strictly positive bytes matching physical storage both at init and after rollout
        for policy in self._all_policies(key_dim=key_dim):
            self.assertGreater(policy.persistent_bytes, 0)
            init_state = policy.init_state(batch_size)
            self.assertEqual(state_storage_bytes(init_state, batch_size), policy.persistent_bytes)
            res = policy.run_stream(batch.aba)
            self.assertEqual(res.persistent_bytes, policy.persistent_bytes)
            self.assertEqual(state_storage_bytes(res.final_state, batch_size), policy.persistent_bytes)

        # Packed covariance is strictly smaller than dense covariance; scalar < diag < packed < dense
        for cls in (ForgettingRidgePolicy, ChangeDetectResetPolicy, DormantBankPolicy):
            b_scalar = cls(key_dim, cov_mode="scalar").persistent_bytes
            b_diag = cls(key_dim, cov_mode="diag").persistent_bytes
            b_packed = cls(key_dim, packed_cov=True).persistent_bytes
            b_dense = cls(key_dim, packed_cov=False).persistent_bytes
            self.assertLess(b_scalar, b_diag)
            self.assertLess(b_diag, b_packed)
            self.assertLess(b_packed, b_dense)

        # Monotonic increase with slot count for DormantBank, SubspaceDormantBank, and SlidingWindow
        dormant_bytes = [DormantBankPolicy(key_dim, num_slots=k).persistent_bytes for k in (0, 1, 2, 4, 6)]
        self.assertEqual(dormant_bytes, sorted(dormant_bytes))
        self.assertEqual(len(set(dormant_bytes)), len(dormant_bytes))

        subspace_bytes = [
            SubspaceDormantBankPolicy(key_dim, subspace_rank=3, num_slots=k).persistent_bytes
            for k in (1, 2, 4, 6)
        ]
        self.assertEqual(subspace_bytes, sorted(subspace_bytes))
        self.assertEqual(len(set(subspace_bytes)), len(subspace_bytes))

        # Theoretical subspace crossover at K = d*r / (d - r) = 24 / 5 = 4.8:
        # At K=4 subspace > full; at K=5 subspace < full!
        self.assertGreater(
            SubspaceDormantBankPolicy(8, subspace_rank=3, num_slots=4).persistent_bytes,
            DormantBankPolicy(8, num_slots=4).persistent_bytes,
        )
        self.assertLess(
            SubspaceDormantBankPolicy(8, subspace_rank=3, num_slots=5).persistent_bytes,
            DormantBankPolicy(8, num_slots=5).persistent_bytes,
        )

        win_bytes = [SlidingWindowRidgePolicy(key_dim, max_slots=m).persistent_bytes for m in (4, 8, 16)]
        self.assertEqual(win_bytes, sorted(win_bytes))
        self.assertEqual(len(set(win_bytes)), len(win_bytes))

    def test_surgical_slot_erasure_eliminates_prior_exposure_advantage(self):
        batch = generate_regime_reactivation(
            seed=101,
            batch_size=48,
            key_dim=8,
            noise_std=0.35,
            snr_delta_over_sigma=1.0,
        )
        policy = DormantBankPolicy(key_dim=8, num_slots=2, mode="prior_shrinkage")
        res_aba = policy.run_stream(batch.aba)
        res_cba = policy.run_stream(batch.cba)
        res_erased = policy.run_stream(batch.aba, erase_slot_a_at_t2=True)

        assert res_erased.erased_slot_a_mask is not None
        # Slot A should have been retained and surgically erased on the vast majority of histories
        self.assertGreater(res_erased.erased_slot_a_mask.float().mean().item(), 0.80)

        aba_early = _phase3_window_mse(
            res_aba.predictions, batch.aba.clean_values, batch.aba.transition_2, 0, 8
        ).mean().item()
        cba_early = _phase3_window_mse(
            res_cba.predictions, batch.cba.clean_values, batch.cba.transition_2, 0, 8
        ).mean().item()
        erased_early = _phase3_window_mse(
            res_erased.predictions, batch.aba.clean_values, batch.aba.transition_2, 0, 8
        ).mean().item()

        # Prior exposure provides a substantial advantage on ABA vs CBA
        exposure_gain = cba_early - aba_early
        self.assertGreater(exposure_gain, 0.25)
        # Surgical erasure destroys that advantage, bringing early MSE back near CBA level
        erasure_drop = erased_early - aba_early
        self.assertGreater(erasure_drop, 0.20)
        self.assertLess(abs(erased_early - cba_early), 0.15)

    def test_slot_oracle_and_prior_shrinkage_vs_hard_switch_and_slot_integrity(self):
        # Use SNR=2.0 where D is far enough from A to clearly separate soft prior shrinkage vs stiff hard lock-in
        batch = generate_regime_reactivation(
            seed=202,
            batch_size=48,
            key_dim=8,
            noise_std=0.35,
            snr_delta_over_sigma=2.0,
        )
        soft = DormantBankPolicy(key_dim=8, num_slots=2, mode="prior_shrinkage", readonly_dormant=True)
        stiff = DormantBankPolicy(key_dim=8, num_slots=2, mode="hard_switch", readonly_dormant=True)
        mutable = DormantBankPolicy(key_dim=8, num_slots=2, mode="prior_shrinkage", readonly_dormant=False)

        # 1. Fixed-byte slot oracle matches or beats non-oracle bank on retained histories
        res_aba = soft.run_stream(batch.aba)
        res_oracle = soft.run_stream(batch.aba, oracle_slot_at_t2=True)
        assert res_oracle.oracle_matched_a_mask is not None
        matched = res_oracle.oracle_matched_a_mask
        self.assertGreater(matched.float().mean().item(), 0.80)

        aba_early_retained = _phase3_window_mse(
            res_aba.predictions, batch.aba.clean_values, batch.aba.transition_2, 0, 8
        )[matched].mean().item()
        oracle_early_retained = _phase3_window_mse(
            res_oracle.predictions, batch.aba.clean_values, batch.aba.transition_2, 0, 8
        )[matched].mean().item()
        self.assertLess(oracle_early_retained, aba_early_retained)

        # 2. On ABD, prior_shrinkage achieves lower late-D lock-in MSE (steps 9-24) than stiff hard_switch
        res_soft_abd = soft.run_stream(batch.abd)
        res_stiff_abd = stiff.run_stream(batch.abd)
        soft_late_d = _phase3_window_mse(
            res_soft_abd.predictions, batch.abd.clean_values, batch.abd.transition_2, 8, 24
        ).mean().item()
        stiff_late_d = _phase3_window_mse(
            res_stiff_abd.predictions, batch.abd.clean_values, batch.abd.transition_2, 8, 24
        ).mean().item()
        self.assertLess(soft_late_d, stiff_late_d)

        # 3. Readonly dormant bank avoids corrupting frozen slot A during ABD compared to mutable writeback
        res_mut_abd = mutable.run_stream(batch.abd)
        soft_probe_a, _, soft_ret = soft.probe_dormant_slot_a(
            res_soft_abd.final_state, batch.probe_a_keys, batch.abd.rule_a
        )
        mut_probe_a, _, _ = mutable.probe_dormant_slot_a(
            res_mut_abd.final_state, batch.probe_a_keys, batch.abd.rule_a
        )
        soft_post_d_a_mse = (soft_probe_a - batch.probe_a_targets).square().mean().item()
        mut_post_d_a_mse = (mut_probe_a - batch.probe_a_targets).square().mean().item()
        self.assertGreater(soft_ret.float().mean().item(), 0.80)
        self.assertLess(soft_post_d_a_mse, mut_post_d_a_mse)
        self.assertLess(soft_post_d_a_mse, 0.15)

    def test_crp_bocpd_oracle_finite_normalized_posterior_and_router_shape(self):
        batch = generate_regime_reactivation(
            seed=303,
            batch_size=8,
            key_dim=8,
            noise_std=0.35,
            phase1_range=(12, 16),
            phase2_range=(12, 16),
            phase3_len=12,
        )
        crp = CRPBOCPDOraclePolicy(key_dim=8, noise_std=0.35, max_hypotheses=12)
        state = crp.init_state(batch_size=8)
        for t in range(batch.aba.keys.shape[1]):
            pred, state, _ = crp.step(
                state,
                batch.aba.keys[:, t],
                batch.aba.values[:, t],
                valid=batch.aba.valid_mask[:, t],
            )
            self.assertTrue(torch.isfinite(pred).all())
            probs = state["probs"]
            self.assertTrue(torch.isfinite(probs).all())
            self.assertTrue((probs >= 0.0).all())
            torch.testing.assert_close(
                probs.sum(dim=-1),
                torch.ones(8, dtype=probs.dtype),
                atol=1e-5,
                rtol=1e-5,
            )

        res_aba = crp.run_stream(batch.aba)
        res_cba = crp.run_stream(batch.cba)
        self.assertTrue(torch.isfinite(res_aba.predictions).all())
        self.assertTrue(torch.isfinite(res_cba.predictions).all())

        # LearnedBankRouter parameter budget (< 400) and valid masked probability outputs
        router = LearnedBankRouter(num_features=ROUTER_NUM_FEATURES, hidden_dim=16)
        self.assertLess(router.count_parameters(), 400)
        bank = DormantBankPolicy(key_dim=8, num_slots=2, router=router)
        res_router = bank.run_stream(batch.aba, return_router_features=True)
        assert res_router.router_features is not None
        self.assertEqual(res_router.router_features.shape[-1], ROUTER_NUM_FEATURES)
        self.assertTrue(torch.isfinite(res_router.predictions).all())
        probs_no_slot = router.predict_probs(
            res_router.router_features[:, 0, :],
            has_valid_slot=torch.zeros(8, dtype=torch.bool),
        )
        self.assertTrue((probs_no_slot[:, 1] < 1e-6).all())
        torch.testing.assert_close(probs_no_slot.sum(dim=-1), torch.ones(8), atol=1e-5, rtol=1e-5)


def _assert_all_finite(test_case: unittest.TestCase, obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(test_case, v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(test_case, v, f"{path}[{idx}]")
    elif isinstance(obj, float):
        test_case.assertTrue(math.isfinite(obj), msg=f"Non-finite float at {path}: {obj}")


def _parse_markdown_table(lines: list[str], header_prefix: str) -> list[list[str]]:
    start_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith(header_prefix):
            start_idx = idx + 2  # skip header and separator row
            break
    if start_idx is None:
        raise AssertionError(f"Could not find markdown table starting with {header_prefix!r}")
    rows: list[list[str]] = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        cells = [c.strip().replace("**", "") for c in stripped.strip("|").split("|")]
        rows.append(cells)
    return rows


class RegimeReactivationStudyAndArtifactTests(unittest.TestCase):
    def test_smoke_study_execution_and_svg_rendering(self):
        results = run_regime_reactivation(
            torch.device("cpu"),
            seed_count=2,
            batch_size=4,
            verify_cpu=False,
        )
        for section in (
            "meta",
            "primary_sweep",
            "snr_phase_diagram",
            "check_a_learned_router",
            "check_b_subspace_eviction",
        ):
            self.assertIn(section, results)

        _assert_all_finite(self, results)
        encoded = json.dumps(results, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["meta"]["seed_count"], 2)
        self.assertEqual(decoded["meta"]["batch_size"], 4)
        self.assertEqual(decoded["meta"]["histories_per_condition"], 8)
        self.assertGreaterEqual(len(decoded["primary_sweep"]["policies"]), 10)
        self.assertEqual(len(decoded["snr_phase_diagram"]["points"]), 3)
        self.assertEqual(len(decoded["check_a_learned_router"]["policies"]), 3)
        self.assertEqual(len(decoded["check_b_subspace_eviction"]["conditions"]), 6)

        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "smoke.svg"
            generate_tradeoff_svg(decoded, svg_path)
            svg_text = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", svg_text.lower())
            self.assertNotIn("inf", svg_text.lower())

    def test_saved_artifacts_match_json_and_are_valid(self):
        repo_root = Path(__file__).resolve().parents[2]
        json_candidates = sorted((repo_root / "memory_gym" / "results").glob("regime_reactivation*.json"))
        self.assertGreaterEqual(len(json_candidates), 1, "Expected saved regime_reactivation*.json artifact.")
        json_path = json_candidates[0]
        svg_path = repo_root / "docs" / "research" / "figures" / "regime_reactivation_tradeoff.svg"
        md_path = repo_root / "docs" / "research" / "REGIME_REACTIVATION.md"
        readme_path = repo_root / "docs" / "research" / "README.md"

        for p in (json_path, svg_path, md_path, readme_path):
            self.assertTrue(p.is_file(), f"Missing required artifact: {p}")

        data = json.loads(json_path.read_text(encoding="utf-8"))
        _assert_all_finite(self, data)

        # SVG structural & finite check
        svg_text = svg_path.read_text(encoding="utf-8")
        svg_root = ET.fromstring(svg_text)
        self.assertTrue(svg_root.tag.endswith("svg"))
        self.assertNotIn("nan", svg_text.lower())
        self.assertNotIn("inf", svg_text.lower())
        for panel_tag in ("(A)", "(B)", "(C)", "(D)"):
            self.assertIn(panel_tag, svg_text)

        # README links to the study and saved results
        readme_text = readme_path.read_text(encoding="utf-8")
        self.assertIn("REGIME_REACTIVATION.md", readme_text)
        self.assertIn(json_path.name, readme_text)

        # Cross-check EVERY numeric table cell in REGIME_REACTIVATION.md against raw JSON
        md_lines = md_path.read_text(encoding="utf-8").splitlines()

        # Table 1: Primary sweep
        t1_rows = _parse_markdown_table(md_lines, "| Policy | Bytes | Early ABA |")
        self.assertEqual(len(t1_rows), len(data["primary_sweep"]["policies"]))
        for row, p in zip(t1_rows, data["primary_sweep"]["policies"]):
            ci = p["exposure_gain_ci95"]
            expected = [
                str(p["persistent_bytes"]),
                f"{p['early_aba_mse']:.4f}",
                f"{p['early_cba_mse']:.4f}",
                f"{p['exposure_gain']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]",
                f"{100.0 * p['b_adaptation_coverage']:.1f}%",
                f"{p['b_adapted_exposure_gain']:+.4f}",
                f"{100.0 * p['abd_false_reactivation_rate']:.1f}%",
                f"{p['abd_early_mse']:.4f}",
                f"{p['abd_late_lockin_mse']:.4f}",
                f"{p['post_d_slot_a_corruption_mse']:.4f}",
                f"{100.0 * p['no_switch_false_switch_rate']:.1f}%",
                f"{p['no_switch_mse']:.4f}",
            ]
            self.assertEqual(row[1:], expected, msg=f"Table 1 mismatch for {p['name']}")

        # Table 2: Surgical slot-erasure & regret decomposition
        t2_rows = _parse_markdown_table(md_lines, "| Policy | Bytes | Intact ABA |")
        by_name = {p["name"]: p for p in data["primary_sweep"]["policies"]}
        t2_names = [
            "dormant_scalar_k1",
            "dormant_diag_k2",
            "dormant_shrink_k1",
            "dormant_shrink_k2",
            "dormant_hard_k2",
            "dormant_shrink_k4",
        ]
        self.assertEqual(len(t2_rows), len(t2_names))
        for row, nm in zip(t2_rows, t2_names):
            p = by_name[nm]
            ci = p["erasure_drop_ci95"]
            expected = [
                str(p["persistent_bytes"]),
                f"{p['early_aba_mse']:.4f}",
                f"{p['aba_erased_a_early_mse']:.4f}",
                f"{p['erasure_drop']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]",
                f"{100.0 * p['slot_oracle_matched_a_rate']:.1f}%",
                f"{p['slot_oracle_early_aba_mse']:.4f}",
                f"{p['eviction_gap']:+.4f}",
                f"{p['routing_gap']:+.4f}",
                f"{p['causal_vs_bocpd_gap']:+.4f}",
            ]
            self.assertEqual(row[1:], expected, msg=f"Table 2 mismatch for {nm}")

        # Table 3: SNR phase diagram
        t3_rows = _parse_markdown_table(md_lines, "| $\\delta/\\sigma$ (8-step KL) |")
        t3_expected = []
        for pt in data["snr_phase_diagram"]["points"]:
            for nm in ("dormant_shrink_k2", "dormant_hard_k2", "dormant_shrink_k2_mutable", "crp_bocpd_oracle"):
                p = next(x for x in pt["policies"] if x["name"] == nm)
                t3_expected.append((
                    f"snr={pt['snr_delta_over_sigma']}:{nm}",
                    [
                        f"{p['early_aba_mse']:.4f}",
                        f"{p['exposure_gain']:+.4f}",
                        f"{100.0 * p['abd_false_reactivation_rate']:.1f}%",
                        f"{p['abd_early_mse']:.4f}",
                        f"{p['abd_late_lockin_mse']:.4f}",
                        f"{p['post_d_slot_a_corruption_mse']:.4f}",
                        f"{100.0 * p['no_switch_false_switch_rate']:.1f}%",
                    ],
                ))
        self.assertEqual(len(t3_rows), len(t3_expected))
        for row, (tag, exp) in zip(t3_rows, t3_expected):
            self.assertEqual(row[2:], exp, msg=f"Table 3 mismatch for {tag}")

        # Table 4: Check A learned router
        t4_rows = _parse_markdown_table(md_lines, "| Policy (Dynamic State) | Static Router |")
        self.assertEqual(len(t4_rows), len(data["check_a_learned_router"]["policies"]))
        for row, p in zip(t4_rows, data["check_a_learned_router"]["policies"]):
            ci = p["exposure_gain_ci95"]
            er = "—" if p["aba_erased_a_early_mse"] is None else f"{p['aba_erased_a_early_mse']:.4f}"
            expected = [
                f"{p['early_aba_mse']:.4f}",
                f"{p['early_cba_mse']:.4f}",
                f"{p['exposure_gain']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]",
                er,
                f"{p['abd_late_lockin_mse']:.4f}",
                f"{p['post_d_slot_a_corruption_mse']:.4f}",
                f"{100.0 * p['no_switch_false_switch_rate']:.1f}%",
            ]
            self.assertEqual(row[2:9], expected, msg=f"Table 4 mismatch for {p['name']}")

        # Table 5: Check B subspace eviction
        t5_rows = _parse_markdown_table(md_lines, "| World | $M$ | Policy |")
        t5_spec = [
            (0, "independent_k4"),
            (0, "subspace_r3_k5"),
            (1, "independent_k4"),
            (1, "subspace_r3_k5"),
            (2, "independent_k4"),
            (2, "subspace_r3_k5"),
            (2, "independent_k5_ref"),
            (2, "crp_bocpd_oracle"),
            (4, "independent_k4"),
            (4, "subspace_r3_k5"),
            (5, "independent_k4"),
            (5, "subspace_r3_k5"),
            (5, "independent_k5_ref"),
            (5, "crp_bocpd_oracle"),
        ]
        self.assertEqual(len(t5_rows), len(t5_spec))
        for row, (ci_idx, nm) in zip(t5_rows, t5_spec):
            cond = data["check_b_subspace_eviction"]["conditions"][ci_idx]
            p = next(x for x in cond["policies"] if x["name"] == nm)
            ci = p["exposure_gain_ci95"]
            expected = [
                str(cond["num_prior_regimes"]),
                str(p["persistent_bytes"]),
                "Yes" if p["within_byte_cap"] else "No",
                f"{p['early_return_mse']:.4f}",
                f"{p['early_control_mse']:.4f}",
                f"{p['exposure_gain']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]",
                "—" if p["slot_oracle_early_return_mse"] is None else f"{p['slot_oracle_early_return_mse']:.4f}",
                "—" if p["slot_oracle_matched_a_rate"] is None else f"{100.0 * p['slot_oracle_matched_a_rate']:.1f}%",
                "—" if p["eviction_gap"] is None else f"{p['eviction_gap']:+.4f}",
            ]
            got = [row[1], row[3], row[4], row[5], row[6], row[7], row[8], row[9], row[10]]
            self.assertEqual(got, expected, msg=f"Table 5 mismatch for {cond['world']}_M{cond['num_prior_regimes']}:{nm}")


if __name__ == "__main__":
    unittest.main()
