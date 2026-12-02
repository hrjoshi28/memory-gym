"""Comprehensive regression and audit tests for the Relearning-Cost Study."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import torch

from memory_gym.experiments.relearning_study import (
    generate_reversal_svg,
    run_relearning_study,
)
from memory_gym.operators.relearning_bank import (
    FP16IndependentBank,
    HybridFullResidualBank,
    LogisticBankRouter,
    MLPBankRouter,
    PackedIndependentBank,
    ROUTER_NUM_FEATURES,
    RankOnlySubspaceBank,
    StructuredResidualBank,
    ValidationTunedLLRGate,
    evaluate_routers_on_forked_states,
    run_forked_phase_controls,
    state_storage_bytes,
    train_bank_router,
)
from memory_gym.tasks.regime_reactivation import generate_regime_reactivation
from memory_gym.tasks.relearning_cost import (
    REGIME_A,
    REGIME_B,
    REGIME_C,
    REGIME_D,
    REGIME_PAD,
    analytical_bayes_id_error,
    analytical_marginal_relearning_value,
    analytical_relearning_mse,
    estimate_stored_variance,
    exact_chi_bayes_id_error,
    exact_population_mse,
    fixed_norm_bayes_id_error,
    generate_abda_reactivation,
    generate_relearning_reversal,
)


def _window_mse(
    preds: torch.Tensor,
    clean_values: torch.Tensor,
    start_steps: torch.Tensor,
    start_offset: int,
    end_offset: int,
) -> torch.Tensor:
    """Per-history mean squared clean error over steps [start_steps + start_offset, start_steps + end_offset)."""
    _, T, _ = preds.shape
    t_grid = torch.arange(T, device=preds.device).unsqueeze(0)
    rel = t_grid - start_steps.unsqueeze(1)
    mask = (rel >= start_offset) & (rel < end_offset)
    sq_err = (preds - clean_values).squeeze(-1).square()
    return (sq_err * mask.to(sq_err.dtype)).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1).to(sq_err.dtype)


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
            start_idx = idx + 2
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


class RelearningCostTaskAndMathTests(unittest.TestCase):
    def test_seed_determinism_and_no_global_rng_mutation(self):
        torch.manual_seed(2026)
        before = torch.get_rng_state().clone()
        abda1 = generate_abda_reactivation(42, 8, snr_delta_over_sigma=1.0)
        rev1 = generate_relearning_reversal(42, 8, snr_delta_over_sigma=1.0)
        after = torch.get_rng_state().clone()
        self.assertTrue(torch.equal(before, after))

        abda2 = generate_abda_reactivation(42, 8, snr_delta_over_sigma=1.0)
        rev2 = generate_relearning_reversal(42, 8, snr_delta_over_sigma=1.0)
        self.assertTrue(torch.equal(abda1.abda.keys, abda2.abda.keys))
        self.assertTrue(torch.equal(abda1.abda.values, abda2.abda.values))
        self.assertTrue(torch.equal(abda1.abca.values, abda2.abca.values))
        self.assertTrue(torch.equal(abda1.cbda.values, abda2.cbda.values))
        self.assertTrue(torch.equal(abda1.no_switch.values, abda2.no_switch.values))
        self.assertTrue(torch.equal(abda1.abda.regime_ids, abda2.abda.regime_ids))

        self.assertTrue(torch.equal(rev1.obs_g1.keys, rev2.obs_g1.keys))
        self.assertTrue(torch.equal(rev1.obs_g1.values, rev2.obs_g1.values))
        self.assertTrue(torch.equal(rev1.obs_g2.keys, rev2.obs_g2.keys))
        self.assertTrue(torch.equal(rev1.obs_g2.values, rev2.obs_g2.values))
        assert rev1.causal_obs_g1 is not None and rev2.causal_obs_g1 is not None
        self.assertTrue(torch.equal(rev1.causal_obs_g1.values, rev2.causal_obs_g1.values))

        abda3 = generate_abda_reactivation(43, 8, snr_delta_over_sigma=1.0)
        rev3 = generate_relearning_reversal(43, 8, snr_delta_over_sigma=1.0)
        self.assertFalse(torch.equal(abda1.abda.keys, abda3.abda.keys))
        self.assertFalse(torch.equal(rev1.obs_g1.keys, rev3.obs_g1.keys))

    def test_abda_geometry_record_sharing_and_regime_lineage(self):
        noise_std = 0.35
        for snr in (0.5, 1.0, 2.0):
            batch = generate_abda_reactivation(
                seed=77,
                batch_size=16,
                key_dim=8,
                noise_std=noise_std,
                snr_delta_over_sigma=snr,
                phase1_range=(20, 36),
                phase2_range=(20, 36),
                phase3_len=24,
                phase4_len=24,
            )
            expected_delta = snr * noise_std
            self.assertAlmostEqual(batch.delta, expected_delta, places=7)

            for rule in (batch.abda.rule_a, batch.abda.rule_b, batch.abda.rule_c, batch.abda.rule_d):
                norms = torch.linalg.vector_norm(rule, dim=-1)
                torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-6, rtol=1e-6)

            zeros = torch.zeros(16)
            torch.testing.assert_close((batch.abda.rule_a * batch.abda.rule_b).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.abda.rule_a * batch.abda.rule_c).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.abda.rule_b * batch.abda.rule_c).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.abda.rule_d * batch.abda.rule_b).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close((batch.abda.rule_d * batch.abda.rule_c).sum(dim=-1), zeros, atol=1e-6, rtol=1e-6)

            dists = torch.linalg.vector_norm(batch.abda.rule_d - batch.abda.rule_a, dim=-1)
            torch.testing.assert_close(dists, torch.full_like(dists, expected_delta), atol=1e-6, rtol=1e-6)

            self.assertGreater(len(torch.unique(batch.abda.transition_1)), 1)
            self.assertGreater(len(torch.unique(batch.abda.transition_2)), 1)
            self.assertTrue(torch.equal(batch.abda.transition_3, batch.abda.transition_2 + 24))
            self.assertTrue(torch.equal(batch.abda.total_len, batch.abda.transition_3 + 24))

            self.assertTrue(torch.equal(batch.abda.keys, batch.abca.keys))
            self.assertTrue(torch.equal(batch.abda.keys, batch.cbda.keys))
            self.assertTrue(torch.equal(batch.abda.keys, batch.no_switch.keys))

            p1 = batch.abda.phase_ids == 0
            p2 = batch.abda.phase_ids == 1
            p3 = batch.abda.phase_ids == 2
            p4 = batch.abda.phase_ids == 3
            pad = ~batch.abda.valid_mask

            # ABDA vs ABCA share Phases 1, 2, 4 bit-for-bit; differ ONLY on Phase 3 (D vs C)
            self.assertTrue(torch.equal(batch.abda.values[p1 | p2 | p4], batch.abca.values[p1 | p2 | p4]))
            self.assertFalse(torch.equal(batch.abda.values[p3], batch.abca.values[p3]))

            # ABDA vs CBDA share Phases 2, 3, 4 bit-for-bit; differ ONLY on Phase 1 (A vs C)
            self.assertTrue(torch.equal(batch.abda.values[p2 | p3 | p4], batch.cbda.values[p2 | p3 | p4]))
            self.assertFalse(torch.equal(batch.abda.values[p1], batch.cbda.values[p1]))

            # Exact evaluator-only regime_ids lineage
            self.assertTrue((batch.abda.regime_ids[p1] == REGIME_A).all())
            self.assertTrue((batch.abda.regime_ids[p2] == REGIME_B).all())
            self.assertTrue((batch.abda.regime_ids[p3] == REGIME_D).all())
            self.assertTrue((batch.abda.regime_ids[p4] == REGIME_A).all())

            self.assertTrue((batch.abca.regime_ids[p1] == REGIME_A).all())
            self.assertTrue((batch.abca.regime_ids[p2] == REGIME_B).all())
            self.assertTrue((batch.abca.regime_ids[p3] == REGIME_C).all())
            self.assertTrue((batch.abca.regime_ids[p4] == REGIME_A).all())

            self.assertTrue((batch.cbda.regime_ids[p1] == REGIME_C).all())
            self.assertTrue((batch.cbda.regime_ids[p2] == REGIME_B).all())
            self.assertTrue((batch.cbda.regime_ids[p3] == REGIME_D).all())
            self.assertTrue((batch.cbda.regime_ids[p4] == REGIME_A).all())

            self.assertTrue((batch.no_switch.regime_ids[batch.no_switch.valid_mask] == REGIME_A).all())
            if pad.any():
                for st in (batch.abda, batch.abca, batch.cbda, batch.no_switch):
                    self.assertTrue((st.regime_ids[pad] == REGIME_PAD).all())
                    self.assertTrue((st.keys[pad] == 0).all())
                    self.assertTrue((st.values[pad] == 0).all())

    def test_relearning_reversal_identity_energy_and_swapped_covariance(self):
        batch = generate_relearning_reversal(
            seed=101,
            batch_size=64,
            num_regimes=6,
            key_dim=8,
            shared_rank=4,
            residual_energy=0.5,
            noise_std=0.35,
            fast_var=2.0,
            slow_var=0.05,
            init_phase_len=28,
            return_len=24,
            include_near_novel_d=True,
            snr_delta_over_sigma=1.0,
        )

        norms = torch.linalg.vector_norm(batch.rules, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            torch.linalg.vector_norm(batch.control_rule, dim=-1),
            torch.ones(64),
            atol=1e-6,
            rtol=1e-6,
        )
        assert batch.rule_d is not None
        torch.testing.assert_close(
            torch.linalg.vector_norm(batch.rule_d, dim=-1),
            torch.ones(64),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            torch.linalg.vector_norm(batch.rule_d - batch.return_rule, dim=-1),
            torch.full((64,), batch.delta),
            atol=1e-6,
            rtol=1e-6,
        )

        # Strictly equal G1 and G2 prior energy (each 0.25) and shared energy (0.5) on every regime
        shared_sq = batch.rules[:, :, list(batch.shared_indices)].square().sum(dim=-1)
        g1_sq = batch.rules[:, :, list(batch.g1_indices)].square().sum(dim=-1)
        g2_sq = batch.rules[:, :, list(batch.g2_indices)].square().sum(dim=-1)
        torch.testing.assert_close(shared_sq, torch.full_like(shared_sq, 0.5), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g1_sq, torch.full_like(g1_sq, 0.25), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g2_sq, torch.full_like(g2_sq, 0.25), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            batch.prior_vars[list(batch.g1_indices)].sum(),
            batch.prior_vars[list(batch.g2_indices)].sum(),
            atol=1e-7,
            rtol=1e-7,
        )

        # obs_g1 vs obs_g2 share EXACT same rules, initial stream records, and isotropic evaluation queries
        init_len = batch.num_regimes * batch.init_phase_len
        self.assertTrue(torch.equal(batch.obs_g1.rules, batch.obs_g2.rules))
        self.assertTrue(torch.equal(batch.obs_g1.return_rule, batch.obs_g2.return_rule))
        self.assertTrue(torch.equal(batch.obs_g1.eval_query_keys, batch.obs_g2.eval_query_keys))
        self.assertTrue(torch.equal(batch.obs_g1.eval_query_targets, batch.obs_g2.eval_query_targets))
        self.assertTrue(torch.equal(batch.obs_g1.keys[:, :init_len], batch.obs_g2.keys[:, :init_len]))
        self.assertTrue(torch.equal(batch.obs_g1.values[:, :init_len], batch.obs_g2.values[:, :init_len]))
        self.assertTrue(torch.equal(batch.obs_g1.regime_ids, batch.obs_g2.regime_ids))

        # Swapped return input covariance: G1 fast / G2 slow in obs_g1; swapped in obs_g2
        ret_g1 = batch.obs_g1.keys[:, init_len:, :]
        ret_g2 = batch.obs_g2.keys[:, init_len:, :]
        var_g1 = ret_g1.square().mean(dim=(0, 1))
        var_g2 = ret_g2.square().mean(dim=(0, 1))

        ratio = batch.fast_var / batch.slow_var
        torch.testing.assert_close(
            ret_g1[:, :, list(batch.g1_indices)].square().mean()
            / ret_g2[:, :, list(batch.g1_indices)].square().mean(),
            torch.tensor(ratio),
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            ret_g2[:, :, list(batch.g2_indices)].square().mean()
            / ret_g1[:, :, list(batch.g2_indices)].square().mean(),
            torch.tensor(ratio),
            atol=1e-4,
            rtol=1e-4,
        )
        self.assertAlmostEqual(var_g1[list(batch.g1_indices)].mean().item(), 2.0, delta=0.25)
        self.assertAlmostEqual(var_g1[list(batch.g2_indices)].mean().item(), 0.05, delta=0.015)
        self.assertAlmostEqual(var_g2[list(batch.g1_indices)].mean().item(), 0.05, delta=0.015)
        self.assertAlmostEqual(var_g2[list(batch.g2_indices)].mean().item(), 2.0, delta=0.25)

        # Control replaces ONLY the returning regime's initial phase
        for b in range(64):
            ret_id = int(batch.return_regime_id[b].item())
            start = ret_id * batch.init_phase_len
            end = start + batch.init_phase_len
            self.assertFalse(
                torch.equal(batch.obs_g1.values[b, start:end], batch.control_obs_g1.values[b, start:end])
            )
            if start > 0:
                self.assertTrue(
                    torch.equal(batch.obs_g1.values[b, :start], batch.control_obs_g1.values[b, :start])
                )
            self.assertTrue(
                torch.equal(batch.obs_g1.values[b, end:], batch.control_obs_g1.values[b, end:])
            )

        assert batch.causal_obs_g1 is not None and batch.causal_obs_g2 is not None
        ret_start = int(batch.causal_obs_g1.return_start[0].item())
        self.assertEqual(ret_start, init_len + batch.novel_d_len)
        self.assertTrue(torch.equal(batch.causal_obs_g1.keys[:, :ret_start], batch.causal_obs_g2.keys[:, :ret_start]))
        self.assertTrue(torch.equal(batch.causal_obs_g1.values[:, :ret_start], batch.causal_obs_g2.values[:, :ret_start]))
        self.assertTrue((batch.causal_obs_g1.regime_ids[:, init_len:ret_start] == batch.num_regimes + 1).all())

    def test_analytical_gaussian_posterior_matches_monte_carlo_and_bayes_id_error(self):
        err_05 = analytical_bayes_id_error(0.5, num_steps=8)
        err_10 = analytical_bayes_id_error(1.0, num_steps=8)
        err_20 = analytical_bayes_id_error(2.0, num_steps=8)
        self.assertAlmostEqual(err_05, 0.2498, delta=0.005)
        self.assertAlmostEqual(err_10, 0.0975, delta=0.005)
        self.assertAlmostEqual(err_20, 0.0111, delta=0.002)
        self.assertEqual(err_10, exact_chi_bayes_id_error(1.0, num_steps=8))
        for snr in (0.5, 1.0, 2.0):
            self.assertGreater(
                exact_chi_bayes_id_error(snr, num_steps=8),
                fixed_norm_bayes_id_error(snr, num_steps=8),
            )

        # Cross-check exact_chi_bayes_id_error against Monte Carlo simulation
        gen = torch.Generator(device="cpu").manual_seed(999)
        for snr, exact_val in ((0.5, err_05), (1.0, err_10), (2.0, err_20)):
            z_mat = torch.randn((20000, 8), generator=gen, dtype=torch.float64)
            s_sqrt = z_mat.square().sum(dim=-1).sqrt()
            mc_err = (0.5 * (1.0 + torch.erf(-snr * s_sqrt / (2.0 * math.sqrt(2.0))))).mean().item()
            self.assertAlmostEqual(exact_val, mc_err, delta=0.005)

        # Analytical Gaussian posterior predictor matches Monte Carlo Bayesian RLS MSE (< 5% rel err)
        batch = generate_relearning_reversal(
            seed=321,
            batch_size=512,
            num_regimes=6,
            key_dim=8,
            shared_rank=4,
            residual_energy=0.5,
            noise_std=0.35,
            fast_var=2.0,
            slow_var=0.05,
            init_phase_len=28,
            return_len=12,
            include_near_novel_d=False,
        )
        d = batch.key_dim
        sigma2 = batch.noise_std ** 2
        stored_vars = estimate_stored_variance(
            batch.prior_vars, batch.init_phase_len, batch.noise_std, mc_samples=2048, mc_seed=17
        )
        stored_vars_t = torch.tensor(stored_vars, dtype=torch.float64)
        prior_vars_t = batch.prior_vars.to(torch.float64)

        b_size = batch.rules.shape[0]
        w_init = torch.zeros((b_size, d), dtype=torch.float64)
        p_init_inv = torch.diag(1.0 / prior_vars_t)
        init_len = batch.num_regimes * batch.init_phase_len
        for b in range(b_size):
            ret_id = int(batch.return_regime_id[b].item())
            s = ret_id * batch.init_phase_len
            e = s + batch.init_phase_len
            x_i = batch.obs_g1.keys[b, s:e].to(torch.float64)
            y_i = batch.obs_g1.values[b, s:e, 0].to(torch.float64)
            prec = p_init_inv + (x_i.T @ x_i) / sigma2
            w_init[b] = torch.linalg.solve(prec, (x_i.T @ y_i) / sigma2)

        masks = {
            "store_g1": [True, True, True, True, True, True, False, False],
            "store_g2": [True, True, True, True, False, False, True, True],
        }
        horizon = 8
        for world_name, stream, lambdas in (
            ("obs_g1", batch.obs_g1, batch.lambdas_g1),
            ("obs_g2", batch.obs_g2, batch.lambdas_g2),
        ):
            ret_x = stream.keys[:, init_len : init_len + horizon].to(torch.float64)
            ret_y = stream.values[:, init_len : init_len + horizon, 0].to(torch.float64)
            true_w = stream.return_rule.to(torch.float64)
            for mask_name, mask in masks.items():
                mask_t = torch.tensor(mask, dtype=torch.bool)
                tau_eff = torch.where(mask_t, stored_vars_t, prior_vars_t)
                prior_prec = torch.diag(1.0 / tau_eff).unsqueeze(0).expand(b_size, -1, -1).clone()
                w_prior = torch.where(mask_t.unsqueeze(0), w_init, torch.zeros_like(w_init))
                rhs = torch.einsum("bij,bj->bi", prior_prec, w_prior)

                emp_steps = []
                prec = prior_prec
                for k in range(horizon):
                    w_hat = torch.linalg.solve(prec, rhs)
                    emp_steps.append(exact_population_mse(w_hat, true_w).mean().item())
                    xk = ret_x[:, k]
                    yk = ret_y[:, k]
                    prec = prec + torch.einsum("bi,bj->bij", xk, xk) / sigma2
                    rhs = rhs + (xk * yk.unsqueeze(-1)) / sigma2

                emp_mean = sum(emp_steps) / horizon
                pred = analytical_relearning_mse(
                    batch.prior_vars,
                    stored_vars,
                    lambdas,
                    batch.query_vars,
                    batch.noise_std,
                    horizon=horizon,
                    stored_mask=mask,
                    mc_samples=2048,
                    mc_seed=0,
                )
                rel_err = abs(pred["mean_mse"] - emp_mean) / emp_mean
                self.assertLess(
                    rel_err,
                    0.05,
                    msg=(
                        f"Analytical vs MC mismatch on {world_name}/{mask_name}: "
                        f"analytical={pred['mean_mse']:.5f}, empirical={emp_mean:.5f}, rel_err={rel_err:.4%}"
                    ),
                )

        dv_g1 = analytical_marginal_relearning_value(
            batch.prior_vars, torch.tensor(stored_vars), batch.lambdas_g1, batch.query_vars, batch.noise_std, horizon=8
        )
        dv_g2 = analytical_marginal_relearning_value(
            batch.prior_vars, torch.tensor(stored_vars), batch.lambdas_g2, batch.query_vars, batch.noise_std, horizon=8
        )
        self.assertGreater(dv_g1[list(batch.g2_indices)].mean().item(), dv_g1[list(batch.g1_indices)].mean().item())
        self.assertGreater(dv_g2[list(batch.g1_indices)].mean().item(), dv_g2[list(batch.g2_indices)].mean().item())

        # Regression test: analytical helpers accept Apple MPS tensors cleanly when available
        if torch.backends.mps.is_available():
            pv_mps = batch.prior_vars.to("mps")
            lm_mps = batch.lambdas_g1.to("mps")
            qv_mps = batch.query_vars.to("mps")
            mask_mps = torch.tensor(masks["store_g2"], device="mps", dtype=torch.bool)
            sv_mps = estimate_stored_variance(pv_mps, batch.init_phase_len, batch.noise_std, mc_samples=256)
            res_mps = analytical_relearning_mse(
                pv_mps, sv_mps, lm_mps, qv_mps, batch.noise_std, stored_mask=mask_mps, mc_samples=256
            )
            self.assertTrue(math.isfinite(res_mps["mean_mse"]))


class RelearningCostPolicyAndControlTests(unittest.TestCase):
    def _all_policies(self, key_dim: int = 8):
        lams_g1 = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.05, 0.05]
        return [
            PackedIndependentBank(key_dim=key_dim, num_slots=5),
            FP16IndependentBank(key_dim=key_dim, num_slots=5),
            FP16IndependentBank(key_dim=key_dim, num_slots=8),
            RankOnlySubspaceBank(key_dim=key_dim, subspace_rank=4, num_slots=6, coord_dtype="fp32", online_basis=True),
            RankOnlySubspaceBank(key_dim=key_dim, subspace_rank=4, num_slots=6, coord_dtype="fp16", online_basis=False),
            HybridFullResidualBank(key_dim=key_dim, subspace_rank=4, num_shared_slots=6, num_full_slots=2, coord_dtype="fp32"),
            HybridFullResidualBank(key_dim=key_dim, subspace_rank=4, num_shared_slots=6, num_full_slots=2, coord_dtype="fp16"),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="relearning_cost", return_lambdas=lams_g1),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="relearning_cost_prior", return_lambdas=lams_g1),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="relearning_cost_online"),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="energy_only"),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="store_g1"),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="store_g2"),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=0, allocation_policy="rank_only"),
            StructuredResidualBank(key_dim=key_dim, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="relearning_cost", coord_dtype="fp16", return_lambdas=lams_g1),
        ]

    def test_exact_physical_byte_accounting_and_fp16_storage(self):
        B = 4
        batch = generate_relearning_reversal(
            seed=17,
            batch_size=B,
            num_regimes=4,
            key_dim=8,
            shared_rank=4,
            init_phase_len=12,
            return_len=10,
            include_near_novel_d=False,
        )

        packed5 = PackedIndependentBank(key_dim=8, num_slots=5)
        self.assertEqual(packed5.persistent_bytes, 413)
        self.assertLessEqual(packed5.persistent_bytes, 413)

        fp16_5 = FP16IndependentBank(key_dim=8, num_slots=5)
        fp16_8 = FP16IndependentBank(key_dim=8, num_slots=8)
        self.assertEqual(fp16_5.persistent_bytes, 333)
        self.assertEqual(fp16_8.persistent_bytes, 420)
        fp16_state = fp16_5.init_state(B)
        self.assertEqual(fp16_state["slot_w_fp16"].dtype, torch.float16)
        self.assertEqual(fp16_state["slot_valid"].dtype, torch.uint8)
        res_fp16 = fp16_5.run_stream(batch.obs_g1)
        self.assertEqual(res_fp16.final_state["slot_w_fp16"].dtype, torch.float16)

        rc = StructuredResidualBank(key_dim=8, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="relearning_cost")
        en = StructuredResidualBank(key_dim=8, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="energy_only")
        g1 = StructuredResidualBank(key_dim=8, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="store_g1")
        g2 = StructuredResidualBank(key_dim=8, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="store_g2")
        onl = StructuredResidualBank(key_dim=8, subspace_rank=4, num_slots=6, m_res=2, allocation_policy="relearning_cost_online")
        self.assertEqual(rc.persistent_bytes, en.persistent_bytes)
        self.assertEqual(rc.persistent_bytes, g1.persistent_bytes)
        self.assertEqual(rc.persistent_bytes, g2.persistent_bytes)
        self.assertEqual(onl.persistent_bytes, rc.persistent_bytes + 16)

        for policy in self._all_policies(key_dim=8):
            init_state = policy.init_state(B)
            phys_init = sum(t.untyped_storage().nbytes() for t in init_state.values()) // B
            self.assertEqual(phys_init, policy.persistent_bytes, msg=f"Init storage mismatch: {policy.__class__.__name__}")
            self.assertEqual(state_storage_bytes(init_state, B), policy.persistent_bytes)
            self.assertEqual(init_state["slot_valid"].dtype, torch.uint8)

            res = policy.run_stream(batch.obs_g1)
            self.assertTrue(torch.isfinite(res.predictions).all())
            phys_final = sum(t.untyped_storage().nbytes() for t in res.final_state.values()) // B
            self.assertEqual(phys_final, policy.persistent_bytes, msg=f"Final storage mismatch: {policy.__class__.__name__}")
            self.assertEqual(res.persistent_bytes, policy.persistent_bytes)

    def test_bitwise_zero_label_and_lineage_leakage_across_all_policies(self):
        batch = generate_relearning_reversal(
            seed=23,
            batch_size=4,
            num_regimes=4,
            key_dim=8,
            shared_rank=4,
            init_phase_len=10,
            return_len=10,
            include_near_novel_d=False,
        )
        stream = batch.obs_g1
        _, T, _ = stream.values.shape
        probe_steps = [0, 9, 10, 20, int(stream.return_start[0].item()), T - 1]

        scrambled_stream = replace(stream, regime_ids=torch.zeros_like(stream.regime_ids))

        for policy in self._all_policies(key_dim=8):
            base = policy.run_stream(stream, supplied_regime_ids=False)
            self.assertTrue(torch.isfinite(base.predictions).all())

            scram = policy.run_stream(scrambled_stream, supplied_regime_ids=False)
            self.assertTrue(
                torch.equal(base.predictions, scram.predictions),
                msg=f"Causal policy {policy.__class__.__name__} leaked stream.regime_ids!",
            )

            for t_corrupt in probe_steps:
                mod_values = stream.values.clone()
                mod_values[:, t_corrupt, :] = mod_values[:, t_corrupt, :] + 1234.5
                mod = policy.run_stream(replace(stream, values=mod_values), supplied_regime_ids=False)
                self.assertTrue(
                    torch.equal(base.predictions[:, : t_corrupt + 1], mod.predictions[:, : t_corrupt + 1]),
                    msg=f"Causal label leakage in {policy.__class__.__name__} at t={t_corrupt}",
                )

            base_sup = policy.run_stream(stream, supplied_regime_ids=True)
            for t_corrupt in (0, int(stream.return_start[0].item()), T - 1):
                mod_values = stream.values.clone()
                mod_values[:, t_corrupt, :] = mod_values[:, t_corrupt, :] - 987.6
                mod_sup = policy.run_stream(replace(stream, values=mod_values), supplied_regime_ids=True)
                self.assertTrue(
                    torch.equal(base_sup.predictions[:, : t_corrupt + 1], mod_sup.predictions[:, : t_corrupt + 1]),
                    msg=f"Supplied-ID label leakage in {policy.__class__.__name__} at t={t_corrupt}",
                )

    def test_forked_state_3step_controls_unrelated_erasure_and_lineage_immunity_to_d(self):
        abda_batch = generate_abda_reactivation(
            seed=202,
            batch_size=64,
            key_dim=8,
            noise_std=0.35,
            snr_delta_over_sigma=1.0,
            phase1_range=(20, 28),
            phase2_range=(20, 28),
            phase3_len=24,
            phase4_len=24,
        )
        policy = PackedIndependentBank(key_dim=8, num_slots=2, mode="prior_shrinkage")
        ctrl_abca = run_forked_phase_controls(
            policy,
            abda_batch.abca,
            switch_step_tensor=abda_batch.abca.transition_3,
        )

        self.assertGreater(ctrl_abca.lineage_retained_mask.float().mean().item(), 0.75)
        self.assertGreater(ctrl_abca.erased_unrelated_mask.float().mean().item(), 0.75)

        ord_mse = _window_mse(ctrl_abca.ordinary.predictions, abda_batch.abca.clean_values, abda_batch.abca.transition_3, 0, 8).mean().item()
        hint_mse = _window_mse(ctrl_abca.t2_hint_only.predictions, abda_batch.abca.clean_values, abda_batch.abca.transition_3, 0, 8).mean().item()
        slot_mse = _window_mse(ctrl_abca.t2_plus_true_slot.predictions, abda_batch.abca.clean_values, abda_batch.abca.transition_3, 0, 8).mean().item()
        erase_true_mse = _window_mse(ctrl_abca.erase_true_slot.predictions, abda_batch.abca.clean_values, abda_batch.abca.transition_3, 0, 8).mean().item()
        erase_unrel_mse = _window_mse(ctrl_abca.erase_unrelated_slot.predictions, abda_batch.abca.clean_values, abda_batch.abca.transition_3, 0, 8).mean().item()

        self.assertLess(slot_mse, hint_mse)
        self.assertLess(hint_mse, ord_mse)
        self.assertGreater(erase_true_mse - ord_mse, 0.25)
        self.assertLess(erase_unrel_mse - ord_mse, 0.08)
        self.assertGreater(erase_true_mse - erase_unrel_mse, 0.25)

        # On ABD (delta = 0.35 < 0.45!), t2_plus_true_slot MUST NEVER be fooled by near-novel D!
        reg_batch = generate_regime_reactivation(
            seed=303,
            batch_size=48,
            key_dim=8,
            noise_std=0.35,
            snr_delta_over_sigma=1.0,
        )
        self.assertLess(reg_batch.delta, policy.oracle_match_tol)
        ctrl_abd = run_forked_phase_controls(
            policy,
            reg_batch.abd,
            switch_step_tensor=reg_batch.abd.transition_2,
        )
        self.assertEqual(ctrl_abd.lineage_retained_mask.sum().item(), 0)
        self.assertEqual(ctrl_abd.erased_true_mask.sum().item(), 0)

        ctrl_abda_p3 = run_forked_phase_controls(
            policy,
            abda_batch.abda,
            switch_step_tensor=abda_batch.abda.transition_2,
        )
        self.assertEqual(ctrl_abda_p3.lineage_retained_mask.sum().item(), 0)

        ctrl_aba = run_forked_phase_controls(
            policy,
            reg_batch.aba,
            switch_step_tensor=reg_batch.aba.transition_2,
        )
        self.assertGreater(ctrl_aba.lineage_retained_mask.float().mean().item(), 0.80)
        aba_ord = _window_mse(ctrl_aba.ordinary.predictions, reg_batch.aba.clean_values, reg_batch.aba.transition_2, 0, 8).mean().item()
        aba_et = _window_mse(ctrl_aba.erase_true_slot.predictions, reg_batch.aba.clean_values, reg_batch.aba.transition_2, 0, 8).mean().item()
        aba_eu = _window_mse(ctrl_aba.erase_unrelated_slot.predictions, reg_batch.aba.clean_values, reg_batch.aba.transition_2, 0, 8).mean().item()
        self.assertGreater(aba_et - aba_ord, 0.20)
        self.assertLess(abs(aba_eu - aba_ord), 0.05)

        gate = ValidationTunedLLRGate(switch_threshold=5.5, reactivate_margin=2.0)
        log_rtr = LogisticBankRouter(num_features=ROUTER_NUM_FEATURES)
        mlp_rtr = MLPBankRouter(num_features=ROUTER_NUM_FEATURES, hidden_dim=16)
        self.assertEqual(gate.count_parameters(), 2)
        self.assertEqual(gate.static_bytes, 8)
        self.assertEqual(log_rtr.count_parameters(), 27)
        self.assertEqual(log_rtr.static_bytes, 108)
        self.assertEqual(mlp_rtr.count_parameters(), 195)
        self.assertEqual(mlp_rtr.static_bytes, 780)

        res_feat = policy.run_stream(reg_batch.aba, return_router_features=True)
        assert res_feat.router_features is not None
        x_f = res_feat.router_features.reshape(-1, ROUTER_NUM_FEATURES)[:128]
        y_f = torch.zeros(128, dtype=torch.long)
        y_f[10:20] = 1
        y_f[20:30] = 2
        stats_log = train_bank_router(log_rtr, x_f, y_f, epochs=20, seed=0)
        stats_mlp = train_bank_router(mlp_rtr, x_f, y_f, epochs=20, seed=0)
        self.assertTrue(math.isfinite(stats_log["final_loss"]))
        self.assertTrue(math.isfinite(stats_mlp["final_loss"]))

        forked_r = evaluate_routers_on_forked_states(
            policy,
            reg_batch.aba,
            {"default": None, "tuned_llr": gate, "logistic": log_rtr, "mlp": mlp_rtr},
        )
        for name, rres in forked_r.items():
            self.assertTrue(torch.isfinite(rres.predictions).all(), msg=f"Non-finite in router {name}")

    def test_exact_preference_reversal_obs_g1_vs_obs_g2(self):
        batch = generate_relearning_reversal(
            seed=404,
            batch_size=128,
            num_regimes=6,
            key_dim=8,
            shared_rank=4,
            residual_energy=0.5,
            noise_std=0.35,
            fast_var=2.0,
            slow_var=0.05,
            init_phase_len=28,
            return_len=16,
            include_near_novel_d=True,
        )

        def _early_pop_mse(pol: StructuredResidualBank, stream, **kw) -> float:
            res = pol.run_stream(stream, return_w_history=True, **kw)
            assert res.w_active_history is not None
            r0 = int(stream.return_start[0].item())
            w_ret = res.w_active_history[:, r0 : r0 + 8]
            true_w = stream.return_rule.unsqueeze(1).expand_as(w_ret)
            return exact_population_mse(w_ret, true_w).mean().item()

        scores = {}
        for world, stream, lams in (
            ("obs_g1", batch.obs_g1, batch.lambdas_g1),
            ("obs_g2", batch.obs_g2, batch.lambdas_g2),
        ):
            scores[world] = {}
            for pname in ("store_g1", "store_g2", "energy_only", "relearning_cost", "relearning_cost_prior"):
                pol = StructuredResidualBank(
                    key_dim=8,
                    subspace_rank=4,
                    num_slots=6,
                    m_res=2,
                    allocation_policy=pname,
                    return_lambdas=lams,
                    prior_vars=batch.prior_vars,
                    query_vars=batch.query_vars,
                    noise_std=batch.noise_std,
                    horizon=8,
                )
                scores[world][pname] = _early_pop_mse(pol, stream, supplied_regime_ids=True)

            cal_batch = generate_relearning_reversal(
                seed=909,
                batch_size=32,
                num_regimes=6,
                key_dim=8,
                shared_rank=4,
                init_phase_len=28,
                return_len=16,
                include_near_novel_d=False,
            )
            cal_stream = cal_batch.obs_g1 if world == "obs_g1" else cal_batch.obs_g2
            onl = StructuredResidualBank(
                key_dim=8,
                subspace_rank=4,
                num_slots=6,
                m_res=2,
                allocation_policy="relearning_cost_online",
                prior_vars=batch.prior_vars,
                query_vars=batch.query_vars,
                noise_std=batch.noise_std,
                horizon=8,
            )
            est_lam = onl.adapt_online_lambdas(cal_stream, supplied_regime_ids=True)
            scores[world]["relearning_cost_online"] = _early_pop_mse(
                onl, stream, supplied_regime_ids=True, init_est_lambdas=est_lam
            )

        self.assertLess(scores["obs_g1"]["store_g2"], scores["obs_g1"]["store_g1"] - 0.08)
        self.assertLess(scores["obs_g2"]["store_g1"], scores["obs_g2"]["store_g2"] - 0.08)
        for rc_name in ("relearning_cost", "relearning_cost_prior", "relearning_cost_online"):
            self.assertLess(scores["obs_g1"][rc_name], scores["obs_g1"]["store_g1"] - 0.08)
            self.assertLess(scores["obs_g2"][rc_name], scores["obs_g2"]["store_g2"] - 0.08)
        self.assertLess(scores["obs_g1"]["relearning_cost"], scores["obs_g1"]["store_g2"])
        self.assertLess(scores["obs_g2"]["relearning_cost"], scores["obs_g2"]["store_g1"])


class RelearningCostStudyAndArtifactTests(unittest.TestCase):
    def test_smoke_study_execution_and_svg_rendering(self):
        results = run_relearning_study(
            torch.device("cpu"),
            seed_count=2,
            batch_size=4,
            verify_cpu=False,
        )
        for section in (
            "meta",
            "part_a1_forked_controls",
            "part_a2_router_audit",
            "part_a3_compression_sweep",
            "part_b_relearning_reversal",
        ):
            self.assertIn(section, results)

        _assert_all_finite(self, results)
        encoded = json.dumps(results, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["meta"]["seed_count"], 2)
        self.assertEqual(decoded["meta"]["batch_size"], 4)
        self.assertEqual(decoded["meta"]["histories_per_condition"], 8)

        # Sanity check: causal slot_recon_mse_overall measures dormant slot reconstruction (<= 1.05), not outgoing rule (~2.0)
        for p in decoded["part_a3_compression_sweep"]["causal_check_425b_alpha05"]:
            self.assertLess(
                p["slot_recon_mse_overall"],
                1.25,
                msg=f"Causal slot_recon_mse_overall looks like outgoing active rule instead of dormant slot: {p}",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "smoke_relearning.svg"
            generate_reversal_svg(decoded, svg_path)
            svg_text = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertNotIn("nan", svg_text.lower())
            self.assertNotIn("inf", svg_text.lower())
            self.assertNotIn("/Users/", svg_text)
            for tag in ("(A)", "(B)", "(C)", "(D)"):
                self.assertIn(tag, svg_text)

    def test_saved_artifacts_match_json_to_4_decimals_and_are_valid(self):
        repo_root = Path(__file__).resolve().parents[2]
        json_path = repo_root / "memory_gym" / "results" / "relearning_study_mps.json"
        svg_path = repo_root / "docs" / "research" / "figures" / "relearning_cost_reversal.svg"
        md_path = repo_root / "docs" / "research" / "RELEARNING_COST.md"
        readme_path = repo_root / "docs" / "research" / "README.md"

        for p in (json_path, svg_path, md_path, readme_path):
            self.assertTrue(p.is_file(), f"Missing required artifact: {p}")

        raw_json_text = json_path.read_text(encoding="utf-8")
        data = json.loads(raw_json_text)
        _assert_all_finite(self, data)
        self.assertNotIn("/Users/", raw_json_text)

        # SVG structural, finiteness, and privacy checks
        svg_text = svg_path.read_text(encoding="utf-8")
        svg_root = ET.fromstring(svg_text)
        self.assertTrue(svg_root.tag.endswith("svg"))
        self.assertNotIn("nan", svg_text.lower())
        self.assertNotIn("inf", svg_text.lower())
        self.assertNotIn("/Users/", svg_text)
        for panel_tag in ("(A)", "(B)", "(C)", "(D)"):
            self.assertIn(panel_tag, svg_text)

        # README links to RELEARNING_COST.md, relearning_study.py, and relearning_study_mps.json
        readme_text = readme_path.read_text(encoding="utf-8")
        self.assertIn("RELEARNING_COST.md", readme_text)
        self.assertIn("relearning_study.py", readme_text)
        self.assertIn("relearning_study_mps.json", readme_text)
        self.assertIn("memory_gym.experiments.relearning_study", readme_text)

        md_text = md_path.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", md_text)
        md_lines = md_text.splitlines()

        # Table 1: B1 Supplied fixed K=5 FP32
        t1_rows = _parse_markdown_table(md_lines, "| World | Policy | Bytes | Early Pop. MSE |")
        b1_fp32 = data["part_b_relearning_reversal"]["b1_supplied_fixed_k5"]["fp32"]
        t1_names = [
            "rank_only_m0",
            "store_g1_m2",
            "store_g2_m2",
            "energy_only_m2",
            "relearning_cost_prior_m2",
            "relearning_cost_m2",
            "relearning_cost_online_m2",
            "full_independent_k5",
        ]
        self.assertEqual(len(t1_rows), 2 * len(t1_names))
        idx = 0
        for world in ("obs_g1", "obs_g2"):
            by_name = {x["name"]: x for x in b1_fp32[world]["policies"]}
            for nm in t1_names:
                row = t1_rows[idx]
                idx += 1
                p = by_name[nm]
                ci = p["paired_gain_pop_ci95"]
                an = "—" if p.get("analytical_mean_mse") is None else f"{p['analytical_mean_mse']:.4f}"
                re = "—" if p.get("analytical_rel_err") is None else f"{100.0 * p['analytical_rel_err']:.2f}%"
                expected = [
                    f"`{world}`",
                    str(p["persistent_bytes"]),
                    f"{p['early_pop_mse']:.4f}",
                    an,
                    re,
                    f"{p['early_preq_mse']:.4f}",
                    f"{p['paired_gain_pop']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]",
                ]
                got = [row[0], row[2], row[3], row[4], row[5], row[6], row[7]]
                self.assertEqual(got, expected, msg=f"Table 1 mismatch for {world}:{nm}")

        # Table 2: B1 Tight-cap crossover vs FP16IndependentBank
        t2_rows = _parse_markdown_table(md_lines, "| Policy | Bytes | `obs_g1` Pop. MSE |")
        tc = data["part_b_relearning_reversal"]["b1_supplied_tight_caps"]
        self.assertEqual(len(t2_rows), len(tc["obs_g1"]))
        for row, p1, p2 in zip(t2_rows, tc["obs_g1"], tc["obs_g2"]):
            expected = [
                str(p1["persistent_bytes"]),
                f"{p1['early_pop_mse']:.4f}",
                f"{p1['paired_gain_pop']:+.4f}",
                f"{p2['early_pop_mse']:.4f}",
                f"{p2['paired_gain_pop']:+.4f}",
            ]
            self.assertEqual(row[1:], expected, msg=f"Table 2 mismatch for {p1['name']}")

        # Table 3: B2 Causal routing survival
        t3_rows = _parse_markdown_table(md_lines, "| Regime | Policy | Bytes | `g1` Pop. MSE |")
        b2 = data["part_b_relearning_reversal"]["b2_causal_survival"]
        idx = 0
        for reg, k1, k2 in (
            ("direct_return", "obs_g1", "obs_g2"),
            ("near_novel_d_return", "causal_obs_g1", "causal_obs_g2"),
        ):
            for p1, p2 in zip(b2[reg][k1]["policies"], b2[reg][k2]["policies"]):
                row = t3_rows[idx]
                idx += 1
                dl = "—" if "novel_d_late_pop_mse" not in p1 else f"{p1['novel_d_late_pop_mse']:.4f}"
                expected = [
                    f"`{reg}`",
                    str(p1["persistent_bytes"]),
                    f"{p1['early_pop_mse']:.4f}",
                    f"{100.0 * p1['return_react8_rate']:.1f}%",
                    f"{p2['early_pop_mse']:.4f}",
                    f"{100.0 * p2['return_react8_rate']:.1f}%",
                    dl,
                ]
                got = [row[0], row[2], row[3], row[4], row[5], row[6], row[7]]
                self.assertEqual(got, expected, msg=f"Table 3 mismatch for {reg}:{p1['name']}")
        self.assertEqual(idx, len(t3_rows))

        # Table 4: A1 Forked-state 3-step controls
        t4_rows = _parse_markdown_table(md_lines, "| Stream | Policy (Bytes) | Ordinary |")
        fc = data["part_a1_forked_controls"]["fork_controls"]
        self.assertEqual(len(t4_rows), len(fc))
        for row, r in zip(t4_rows, fc):
            expected = [
                f"`{r['stream']}`",
                f"{r['ordinary_mse']:.4f}",
                f"{r['t2_hint_only_mse']:.4f}",
                f"{r['t2_plus_true_slot_mse']:.4f}",
                f"{r['switching_gap']:+.4f}",
                f"{r['recognition_gap']:+.4f}",
                f"{r['erase_true_slot_mse']:.4f} ({r['erase_true_delta']:+.4f})",
                f"{r['erase_unrelated_slot_mse']:.4f} ({r['erase_unrelated_delta']:+.4f})",
                f"{100.0 * r['lineage_retention_rate']:.1f}%",
                f"{100.0 * r['erased_unrelated_rate']:.1f}%",
            ]
            got = [row[0]] + row[2:]
            self.assertEqual(got, expected, msg=f"Table 4 mismatch for {r['stream']}_K{r['num_slots']}")

        # Table 5: A2 Router complexity audit
        t5_rows = _parse_markdown_table(md_lines, "| Router | Static Params (Bytes) | ID ABA |")
        a2 = data["part_a2_router_audit"]
        id_m = {x["name"]: x for x in a2["id_3phase"]}
        ab_m = {x["name"]: x for x in a2["phase4_abda"]}
        sh_m = {x["name"]: x for x in a2["ood_short_dwell"]["routers"]}
        lg_m = {x["name"]: x for x in a2["ood_long_dwell"]["routers"]}
        s2_m = {
            x["name"]: x
            for x in next(p for p in a2["ood_snr_sweep"] if abs(p["snr_delta_over_sigma"] - 2.0) < 1e-6)["routers"]
        }
        r_names = ["default_llr", "val_tuned_llr", "logistic_27p", "mlp_195p"]
        self.assertEqual(len(t5_rows), len(r_names))
        for row, nm in zip(t5_rows, r_names):
            r_id, r_ab, r_sh, r_lg, r_s2 = id_m[nm], ab_m[nm], sh_m[nm], lg_m[nm], s2_m[nm]
            expected = [
                f"`{nm}`",
                f"{r_id['router_params']} ({r_id['router_static_bytes']} B)",
                f"{r_id['early_aba_mse']:.4f}",
                f"{r_id['paired_gain']:+.4f}",
                f"{100.0 * r_id['no_switch_false_rate']:.1f}%",
                f"{r_ab['phase4_abda_early_mse']:.4f}",
                f"{r_ab['d_damage_abda_minus_abca']:+.4f}",
                f"{r_sh['early_aba_mse']:.4f}",
                f"{r_lg['early_aba_mse']:.4f} ({100.0 * r_lg['no_switch_false_rate']:.1f}%)",
                f"{r_s2['abd_late_lockin_mse']:.4f}",
            ]
            self.assertEqual(row, expected, msg=f"Table 5 mismatch for {nm}")

        # Table 6: A3 Multi-cap compression sweep
        t6_rows = _parse_markdown_table(md_lines, "| $\\alpha_{\\text{res}}$ / Mode | Cap (B) | Policy |")
        a3 = data["part_a3_compression_sweep"]
        sup_map = {}
        for cell in a3["supplied_id_sweep"]:
            alpha = round(cell["residual_energy"], 2)
            for cap_obj in cell["caps"]:
                cap = cap_obj["byte_cap"]
                for p in cap_obj["policies"]:
                    sup_map[(alpha, cap, p["family"])] = p
        causal_map = {p["family"]: p for p in a3["causal_check_425b_alpha05"]}

        for p in a3["causal_check_425b_alpha05"]:
            self.assertLess(
                p["slot_recon_mse_overall"],
                1.0,
                msg=f"Saved causal_check_425b_alpha05 slot_recon_mse_overall should reflect dormant slot, got {p}",
            )

        t6_spec = [
            ("sup", 0.0, 280, "packed_fp32"),
            ("sup", 0.0, 280, "fp16_independent"),
            ("sup", 0.0, 280, "rank_only_subspace"),
            ("sup", 0.0, 280, "hybrid_full_residual"),
            ("sup", 0.0, 360, "packed_fp32"),
            ("sup", 0.0, 360, "fp16_independent"),
            ("sup", 0.0, 360, "rank_only_subspace"),
            ("sup", 0.0, 360, "hybrid_full_residual"),
            ("sup", 0.5, 280, "packed_fp32"),
            ("sup", 0.5, 280, "fp16_independent"),
            ("sup", 0.5, 280, "rank_only_subspace"),
            ("sup", 0.5, 280, "hybrid_full_residual"),
            ("sup", 0.5, 360, "packed_fp32"),
            ("sup", 0.5, 360, "fp16_independent"),
            ("sup", 0.5, 360, "rank_only_subspace"),
            ("sup", 0.5, 360, "hybrid_full_residual"),
            ("sup", 0.5, 425, "packed_fp32"),
            ("sup", 0.5, 425, "fp16_independent"),
            ("sup", 0.5, 425, "rank_only_subspace"),
            ("sup", 0.5, 425, "hybrid_full_residual"),
            ("sup", 1.0, 360, "fp16_independent"),
            ("sup", 1.0, 425, "packed_fp32"),
            ("sup", 1.0, 425, "fp16_independent"),
            ("causal", 0.5, 425, "packed_fp32"),
            ("causal", 0.5, 425, "fp16_independent"),
            ("causal", 0.5, 425, "rank_only_subspace"),
            ("causal", 0.5, 425, "hybrid_full_residual"),
        ]
        self.assertEqual(len(t6_rows), len(t6_spec))
        for row, (mode, alpha, cap, fam) in zip(t6_rows, t6_spec):
            p = sup_map[(alpha, cap, fam)] if mode == "sup" else causal_map[fam]
            expected = [
                str(cap),
                str(p["persistent_bytes"]),
                f"{100.0 * p['lineage_eviction_rate']:.1f}%",
                f"{p['slot_recon_mse_overall']:.4f}",
                f"{p['early_return_pop_mse']:.4f}",
                f"{p['paired_gain_pop']:+.4f}",
            ]
            got = [row[1], row[3], row[4], row[5], row[6], row[7]]
            self.assertEqual(got, expected, msg=f"Table 6 mismatch for {mode}:{alpha}:{cap}:{fam}")


if __name__ == "__main__":
    unittest.main()
