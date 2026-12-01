"""Thorough unit tests for MemoryGym operators (Phases 02-05), EndToEndMemoryModel, and theory checks."""

from __future__ import annotations

import math
import unittest

import torch

from memory_gym.operators import (
    DecoupledEraseWriteMemory,
    DeltaRuleMemory,
    EndToEndMemoryModel,
    GatedDeltaRuleMemory,
    LinearAttentionMemory,
    MultiTimescaleSSMMemory,
    OnlineRidgeRegressionMemory,
    SoftmaxAttentionMemory,
    SparseMemoryMoE,
    StructuralEpisodicMemory,
    TiedKVAttentionMemory,
    TTTNonlinearEpisodicMemory,
    build_matched_e2e_model,
    build_operator,
    run_all_theory_checks,
)
from memory_gym.tasks import (
    generate_m1_associative,
    generate_m4_latent_world,
    generate_m5_memory_editing,
    generate_m6_compositional,
    generate_m8_rule_shift,
)


class TestMemoryOperators(unittest.TestCase):
    def _all_operator_cases(self, key_dim: int = 8, value_dim: int = 8):
        return [
            ("softmax_attention", SoftmaxAttentionMemory(key_dim, value_dim)),
            ("softmax_bounded", SoftmaxAttentionMemory(key_dim, value_dim, max_slots=5)),
            ("tied_kv_softmax", TiedKVAttentionMemory(key_dim, value_dim, mode="softmax")),
            ("tied_kv_linear", TiedKVAttentionMemory(key_dim, value_dim, mode="linear")),
            ("linear_attention", LinearAttentionMemory(key_dim, value_dim)),
            ("linear_attention_bias", LinearAttentionMemory(key_dim, value_dim, use_bias=True)),
            ("delta_rule", DeltaRuleMemory(key_dim, value_dim, learnable_eta=True)),
            ("delta_rule_bias", DeltaRuleMemory(key_dim, value_dim, use_bias=True)),
            ("gated_delta_rule", GatedDeltaRuleMemory(key_dim, value_dim, learnable=True)),
            ("gated_delta_rule_bias", GatedDeltaRuleMemory(key_dim, value_dim, learnable=False, use_bias=True)),
            (
                "structural_episodic_rls",
                StructuralEpisodicMemory(key_dim, value_dim, episodic_slots=4, structural_mode="rls"),
            ),
            (
                "structural_episodic_delta",
                StructuralEpisodicMemory(key_dim, value_dim, episodic_slots=4, structural_mode="delta"),
            ),
            ("online_ridge_regression", OnlineRidgeRegressionMemory(key_dim, value_dim)),
            (
                "online_ridge_forgetting",
                OnlineRidgeRegressionMemory(key_dim, value_dim, forgetting_factor=0.90, use_bias=True),
            ),
            ("decoupled_erase_write", DecoupledEraseWriteMemory(key_dim, value_dim)),
            (
                "decoupled_erase_write_learnable",
                DecoupledEraseWriteMemory(key_dim, value_dim, learnable_erase=True),
            ),
            ("multi_timescale_ssm", MultiTimescaleSSMMemory(key_dim, value_dim, num_scales=4)),
            (
                "ttt_nonlinear_episodic",
                TTTNonlinearEpisodicMemory(
                    key_dim, value_dim, hidden_dim=12, episodic_slots=4, ttt_steps=2, replay_window=8
                ),
            ),
            (
                "sparse_memory_moe",
                SparseMemoryMoE(key_dim, value_dim, lookup_slots=4, num_ssm_scales=3),
            ),
        ]

    def test_shapes_differentiability_5op_and_costs_all_operators(self) -> None:
        batch_size, num_writes, num_queries, d_k, d_v = 3, 10, 6, 8, 8
        gen = torch.Generator().manual_seed(101)
        base_wk = torch.randn((batch_size, num_writes, d_k), generator=gen)
        base_wv = torch.randn((batch_size, num_writes, d_v), generator=gen)
        base_qk = torch.randn((batch_size, num_queries, d_k), generator=gen)

        for name, op in self._all_operator_cases(d_k, d_v):
            with self.subTest(operator=name):
                wk = base_wk.clone().requires_grad_(True)
                wv = base_wv.clone().requires_grad_(True)
                qk = base_qk.clone().requires_grad_(True)

                preds, state, cost = op.run_episode(wk, wv, qk)
                self.assertEqual(tuple(preds.shape), (batch_size, num_queries, d_v))
                self.assertTrue(torch.isfinite(preds).all())

                # Verify 5-op (access -> readout -> integrate) matches retrieve_batch
                q0 = qk[:, 0, :]
                cands = op.access(state, q0)
                read = op.readout(cands, q0)
                out_5op = op.integrate(read, q0)
                self.assertEqual(tuple(out_5op.shape), (batch_size, d_v))
                self.assertTrue(torch.allclose(out_5op, preds[:, 0, :], atol=1e-5, rtol=1e-5))

                # Also verify torch.no_grad() execution succeeds (critical for TTT manual backprop!)
                with torch.no_grad():
                    preds_ng, _, _ = op.run_episode(base_wk, base_wv, base_qk)
                    self.assertTrue(torch.allclose(preds_ng, preds.detach(), atol=1e-5, rtol=1e-5))

                # Autograd differentiability
                loss = preds.pow(2).mean()
                loss.backward()
                self.assertIsNotNone(wv.grad)
                self.assertIsNotNone(qk.grad)
                self.assertTrue(torch.isfinite(wv.grad).all())
                self.assertTrue(torch.isfinite(qk.grad).all())
                self.assertGreater(float(wv.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(qk.grad.abs().sum().item()), 0.0)
                if op.spec.decoupled_kv:
                    self.assertIsNotNone(wk.grad)
                    self.assertTrue(torch.isfinite(wk.grad).all())
                    self.assertGreater(float(wk.grad.abs().sum().item()), 0.0)

                # Cost accounting: positive state_floats, state_bits, FLOPs
                self.assertGreater(cost.state_floats, 0)
                self.assertEqual(cost.state_bits, cost.state_floats * op.bits_per_float)
                self.assertAlmostEqual(cost.state_bytes, cost.state_bits / 8.0, places=6)
                self.assertGreater(cost.write_flops, 0)
                self.assertGreater(cost.read_flops, 0)
                self.assertEqual(cost.total_flops, cost.write_flops + cost.read_flops)

    def test_exact_state_floats_accounting(self) -> None:
        B, T, d_k, d_v = 2, 12, 6, 4
        wk = torch.randn(B, T, d_k)
        wv = torch.randn(B, T, d_v)
        qk = torch.randn(B, 3, d_k)

        # Unbounded & bounded softmax
        _, _, c_sm = SoftmaxAttentionMemory(d_k, d_v).run_episode(wk, wv, qk)
        self.assertEqual(c_sm.state_floats, T * (d_k + d_v))
        _, _, c_smb = SoftmaxAttentionMemory(d_k, d_v, max_slots=5).run_episode(wk, wv, qk)
        self.assertEqual(c_smb.state_floats, 5 * (d_k + d_v))

        # Tied KV softmax vs linear
        wk6, wv6, qk6 = torch.randn(B, T, d_k), torch.randn(B, T, d_k), torch.randn(B, 3, d_k)
        _, _, c_tk_sm = TiedKVAttentionMemory(d_k, d_k, mode="softmax").run_episode(wk6, wv6, qk6)
        self.assertEqual(c_tk_sm.state_floats, T * d_k)
        _, _, c_tk_lin = TiedKVAttentionMemory(d_k, d_k, mode="linear").run_episode(wk6, wv6, qk6)
        self.assertEqual(c_tk_lin.state_floats, d_k * d_k)
        with self.assertRaises(ValueError):
            TiedKVAttentionMemory(key_dim=6, value_dim=4)

        # Fast-weight operators with and without bias
        for cls in (LinearAttentionMemory, DeltaRuleMemory, GatedDeltaRuleMemory):
            _, _, c_no_b = cls(d_k, d_v, use_bias=False).run_episode(wk, wv, qk)
            self.assertEqual(c_no_b.state_floats, d_v * d_k)
            _, _, c_b = cls(d_k, d_v, use_bias=True).run_episode(wk, wv, qk)
            self.assertEqual(c_b.state_floats, d_v * (d_k + 1))

        # StructuralEpisodicMemory honest accounting
        se_rls = StructuralEpisodicMemory(d_k, d_v, episodic_slots=6, structural_mode="rls", use_bias=True)
        _, st_rls, c_rls = se_rls.run_episode(wk, wv, qk)
        stored_rls = int(st_rls["ep_valid"].sum(dim=-1).max().item())
        aug = d_k + 1
        self.assertEqual(
            c_rls.state_floats, d_v * d_k + d_v + aug * aug + stored_rls * (d_k + d_v)
        )

        # Phase 05 operators honest accounting
        _, _, c_orr = OnlineRidgeRegressionMemory(d_k, d_v, use_bias=True).run_episode(wk, wv, qk)
        self.assertEqual(c_orr.state_floats, d_v * aug + aug * aug)

        _, _, c_eda = DecoupledEraseWriteMemory(d_k, d_v, use_bias=False).run_episode(wk, wv, qk)
        self.assertEqual(c_eda.state_floats, d_v * d_k + d_k * d_k)

        _, _, c_ssm = MultiTimescaleSSMMemory(d_k, d_v, num_scales=4).run_episode(wk, wv, qk)
        self.assertEqual(c_ssm.state_floats, 4 * d_v * d_k)

        ttt = TTTNonlinearEpisodicMemory(d_k, d_v, hidden_dim=12, episodic_slots=4, ttt_steps=1, replay_window=6)
        _, st_ttt, c_ttt = ttt.run_episode(wk, wv, qk)
        mlp_f = 12 * d_k + 12 + d_v * 12 + d_v + d_v * d_k + d_v
        ep_f = int(st_ttt["ep_valid"].sum(dim=-1).max().item()) * (d_k + d_v)
        buf_f = int(st_ttt["buf_valid"].sum(dim=-1).max().item()) * (d_k + d_v)
        self.assertEqual(c_ttt.state_floats, mlp_f + ep_f + buf_f)

        moe = SparseMemoryMoE(d_k, d_v, lookup_slots=4, num_ssm_scales=3)
        _, st_moe, c_moe = moe.run_episode(wk, wv, qk)
        stored_lk = int(st_moe["lk_valid"].sum(dim=-1).max().item())
        expected_moe = (d_v * aug + aug * aug) + (3 * d_v * d_k) + stored_lk * (d_k + d_v) + 2
        self.assertEqual(c_moe.state_floats, expected_moe)

    def test_unbiased_nlms_on_non_unit_keys(self) -> None:
        """Unbiased NLMS DeltaRule & GatedDeltaRule remain scale-consistent on non-unit M4 vectors."""
        gen = torch.Generator().manual_seed(77)
        B, T, d_k, d_v = 4, 80, 6, 4
        W = torch.randn((B, d_k, d_v), generator=gen) / math.sqrt(d_v)
        b = torch.randn((B, 1, d_v), generator=gen) * 0.3
        # Non-unit keys with norm ~ 3.0 (far from 1.0!)
        x_train = torch.randn((B, T, d_k), generator=gen) * 1.2
        y_train = torch.bmm(x_train, W) + b
        x_test = torch.randn((B, 16, d_k), generator=gen) * 2.5
        y_test = torch.bmm(x_test, W) + b

        op = DeltaRuleMemory(d_k, d_v, eta=0.6, normalize_keys=True, use_bias=True)
        preds, _, _ = op.run_episode(x_train, y_train, x_test)
        ood_mse = float((preds - y_test).pow(2).mean().item())
        self.assertLess(ood_mse, 0.02)

        # Single non-unit key exact overwrite with eta=1.0
        k_big = torch.tensor([[[3.0, 4.0]]], dtype=torch.float32)  # ||k|| = 5
        v1 = torch.tensor([[[1.0, -1.0]]], dtype=torch.float32)
        v2 = torch.tensor([[[-2.0, 5.0]]], dtype=torch.float32)
        for op_s in (
            DeltaRuleMemory(2, 2, eta=1.0, normalize_keys=True),
            GatedDeltaRuleMemory(2, 2, decay=0.95, eta=1.0, normalize_keys=True, learnable=False),
        ):
            y_out, _, _ = op_s.run_episode(
                torch.cat([k_big, k_big], dim=1),
                torch.cat([v1, v2], dim=1),
                k_big,
            )
            self.assertTrue(torch.allclose(y_out, v2, atol=1e-4))

    def test_structural_episodic_ablations(self) -> None:
        ep = generate_m4_latent_world(
            batch_size=4,
            num_train=32,
            num_test_id=12,
            num_test_ood=12,
            key_dim=8,
            value_dim=8,
            world="linear_with_exceptions",
            exception_frac=0.25,
            seed=7,
        )
        full = StructuralEpisodicMemory(8, 8, episodic_slots=8, structural_mode="rls")
        rls_only = StructuralEpisodicMemory(8, 8, episodic_slots=0, structural_mode="rls")
        no_huber = StructuralEpisodicMemory(8, 8, episodic_slots=8, structural_mode="rls", use_huber=False)
        no_drift = StructuralEpisodicMemory(
            8, 8, episodic_slots=8, structural_mode="rls", use_drift_correction=False
        )

        def eval_masks(op):
            preds, _, _ = op.run_episode(ep.write_keys, ep.write_values, ep.query_keys)
            sq = (preds - ep.query_targets).pow(2).mean(dim=-1)
            return {k: float(sq[m].mean().item()) for k, m in ep.query_masks.items() if m.any()}

        m_full = eval_masks(full)
        m_rls = eval_masks(rls_only)
        m_nh = eval_masks(no_huber)
        m_nd = eval_masks(no_drift)

        self.assertLess(m_full["seen_structural"], 0.05)
        self.assertLess(m_full["seen_exception"], 0.05)
        self.assertLess(m_full["unseen_ood"], 0.05)
        # Removing episodic slots hurts exception recall dramatically
        self.assertGreater(m_rls["seen_exception"], 4.0 * m_full["seen_exception"])
        # Removing Huber outlier protection degrades OOD extrapolation
        self.assertGreater(m_nh["unseen_ood"], m_full["unseen_ood"])
        # Removing drift correction increases exception error
        self.assertGreater(m_nd["seen_exception"], m_full["seen_exception"])

    def test_phase05_scientific_properties_and_multihop(self) -> None:
        # 1. OnlineRidgeRegressionMemory matches closed-form Ridge Regression
        gen = torch.Generator().manual_seed(55)
        B, N, d = 2, 10, 6
        ridge = 1e-2
        K = torch.randn((B, N, d), generator=gen)
        V = torch.randn((B, N, d), generator=gen)
        Q = torch.randn((B, 5, d), generator=gen)
        orr = OnlineRidgeRegressionMemory(d, d, rls_ridge=ridge, forgetting_factor=1.0, use_bias=False)
        y_online, _, _ = orr.run_episode(K, V, Q)
        # Closed-form: M = V^T K (K^T K + lambda I)^-1
        KtK = torch.bmm(K.transpose(1, 2), K) + ridge * torch.eye(d).unsqueeze(0)
        M_closed = torch.bmm(V.transpose(1, 2), K) @ torch.linalg.inv(KtK)
        y_closed = torch.bmm(Q, M_closed.transpose(1, 2))
        self.assertTrue(torch.allclose(y_online, y_closed, atol=1e-4, rtol=1e-4))

        # 2. DecoupledEraseWriteMemory reduces untouched interference on correlated M5 vs DeltaRule
        ep_m5_corr = generate_m5_memory_editing(
            batch_size=4, num_keys=10, num_edits=4, key_dim=12, value_dim=12, key_correlation=0.5, seed=9
        )
        eda = DecoupledEraseWriteMemory(12, 12)
        dr = DeltaRuleMemory(12, 12, eta=1.0, normalize_keys=True)
        y_eda, _, _ = eda.run_episode(ep_m5_corr.write_keys, ep_m5_corr.write_values, ep_m5_corr.query_keys)
        y_dr, _, _ = dr.run_episode(ep_m5_corr.write_keys, ep_m5_corr.write_values, ep_m5_corr.query_keys)
        untouched = ep_m5_corr.query_masks["untouched"]
        eda_unt_mse = float((y_eda - ep_m5_corr.query_targets).pow(2).mean(dim=-1)[untouched].mean().item())
        dr_unt_mse = float((y_dr - ep_m5_corr.query_targets).pow(2).mean(dim=-1)[untouched].mean().item())
        self.assertLess(eda_unt_mse, 0.5 * dr_unt_mse)

        # 3. MultiTimescaleSSMMemory half-lives are strictly ordered & positive
        ssm = MultiTimescaleSSMMemory(8, 8, num_scales=4, min_decay=0.65, max_decay=0.995)
        hl = ssm.half_lives
        self.assertEqual(hl.shape, (4,))
        self.assertTrue(torch.all(hl > 0))
        self.assertTrue(torch.all(hl[:-1] > hl[1:]))

        # 4. OnlineRidgeRegressionMemory with forgetting adapts to M8 linear rule shift
        ep_m8 = generate_m8_rule_shift(
            batch_size=4, num_phase1=24, num_phase2=24, key_dim=8, value_dim=8, world="linear", seed=3
        )
        orf = OnlineRidgeRegressionMemory(8, 8, forgetting_factor=0.88, use_bias=True)
        y_orf, _, _ = orf.run_episode(ep_m8.write_keys, ep_m8.write_values, ep_m8.query_keys)
        ood_mse_orf = float(
            (y_orf - ep_m8.query_targets).pow(2).mean(dim=-1)[ep_m8.query_masks["new_rule_ood"]].mean().item()
        )
        self.assertLess(ood_mse_orf, 0.05)

        # 5. Multi-hop retrieval on M6 compositional chains (hops=2)
        ep_m6 = generate_m6_compositional(batch_size=4, num_chains=5, key_dim=16, value_dim=16, seed=12)
        for op_name in ("softmax_attention", "online_ridge_regression", "sparse_memory_moe"):
            op = build_operator(
                op_name,
                16,
                16,
                **({"beta": 12.0} if op_name == "softmax_attention" else {}),
            )
            preds_2h, _, cost_2h = op.run_episode(
                ep_m6.write_keys, ep_m6.write_values, ep_m6.query_keys, hops=2
            )
            _, _, cost_1h = op.run_episode(
                ep_m6.write_keys, ep_m6.write_values, ep_m6.query_keys, hops=1
            )
            self.assertEqual(cost_2h.read_flops, 2 * cost_1h.read_flops)
            two_hop = ep_m6.query_masks["two_hop"]
            cos_2h = float(
                torch.nn.functional.cosine_similarity(
                    preds_2h[two_hop], ep_m6.query_targets[two_hop], dim=-1
                ).mean().item()
            )
            self.assertGreater(cos_2h, 0.85, f"Low 2-hop cosine for {op_name}: {cos_2h}")

    def test_build_operator_registry(self) -> None:
        names = [
            "softmax_attention",
            "softmax_bounded",
            "tied_kv_attention",
            "linear_attention",
            "delta_rule",
            "gated_delta_rule",
            "structural_episodic",
            "structural_episodic_delta",
            "online_ridge_regression",
            "online_ridge_forgetting",
            "decoupled_erase_write",
            "multi_timescale_ssm",
            "ttt_nonlinear_episodic",
            "sparse_memory_moe",
        ]
        for name in names:
            op = build_operator(name, key_dim=8, value_dim=8)
            self.assertEqual(op.key_dim, 8)
            self.assertEqual(op.value_dim, 8)
        with self.assertRaises(ValueError):
            build_operator("nonexistent_op", key_dim=8, value_dim=8)

    def test_run_all_theory_checks(self) -> None:
        result = run_all_theory_checks()
        self.assertTrue(result["all_passed"])
        self.assertEqual(result["num_passed"], 6)
        self.assertEqual(result["num_total"], 6)
        self.assertEqual(len(result["checks"]), 6)

        by_name = {c["name"]: c for c in result["checks"]}
        expected_names = {
            "programmable_associative_memory",
            "tied_vs_decoupled_rotation",
            "softmax_potential_and_jacobian",
            "linear_attention_is_gd",
            "additive_vs_delta_rewriting",
            "ridge_regression_whitening",
        }
        self.assertEqual(set(by_name.keys()), expected_names)

        # Tight numerical bounds for all 6 checks
        c1 = by_name["programmable_associative_memory"]
        self.assertTrue(c1["passed"])
        self.assertLess(c1["metrics"]["context_a_max_l2_error"], 1e-2)
        self.assertLess(c1["metrics"]["context_b_max_l2_error"], 1e-2)
        self.assertGreater(c1["metrics"]["dax_output_shift_l2"], 1.7)

        c2 = by_name["tied_vs_decoupled_rotation"]
        self.assertTrue(c2["passed"])
        self.assertLess(c2["metrics"]["tied_symmetry_residual"], 1e-12)
        self.assertGreaterEqual(c2["metrics"]["tied_min_eigenvalue"], -1e-12)
        self.assertGreaterEqual(c2["metrics"]["tied_rotation_frobenius_error"], math.sqrt(2.0) - 1e-6)
        self.assertLess(c2["metrics"]["decoupled_rotation_frobenius_error"], 1e-12)
        self.assertLess(c2["metrics"]["decoupled_query_35deg_l2_error"], 1e-12)

        c3 = by_name["softmax_potential_and_jacobian"]
        self.assertTrue(c3["passed"])
        self.assertLess(c3["metrics"]["grad_phi_residual"], 1e-10)
        self.assertLess(c3["metrics"]["tied_jacobian_cov_residual"], 1e-10)
        self.assertLess(c3["metrics"]["tied_jacobian_symmetry_residual"], 1e-10)
        self.assertGreaterEqual(c3["metrics"]["tied_jacobian_min_eigenvalue"], -1e-10)
        self.assertLess(c3["metrics"]["decoupled_jacobian_cov_residual"], 1e-10)
        self.assertGreater(c3["metrics"]["decoupled_jacobian_asymmetry_norm"], 0.1)

        c4 = by_name["linear_attention_is_gd"]
        self.assertTrue(c4["passed"])
        self.assertLess(c4["metrics"]["weight_matrix_frobenius_diff"], 1e-12)
        self.assertLess(c4["metrics"]["query_output_frobenius_diff"], 1e-12)

        c5 = by_name["additive_vs_delta_rewriting"]
        self.assertTrue(c5["passed"])
        self.assertAlmostEqual(c5["metrics"]["unit_key_additive_overwrite_error"], 2.0, places=6)
        self.assertLess(c5["metrics"]["unit_key_delta_overwrite_error"], 1e-6)
        sweep = c5["metrics"]["interference_sweep"]
        self.assertEqual([row["rho"] for row in sweep], [0.0, 0.25, 0.5, 0.75, 0.9])
        self.assertLess(sweep[0]["delta_untouched_error"], 1e-6)
        self.assertGreater(sweep[-1]["delta_untouched_error"], 0.5)

        c6 = by_name["ridge_regression_whitening"]
        self.assertTrue(c6["passed"])
        self.assertAlmostEqual(c6["metrics"]["mean_off_diag_cosine"], 0.85, places=6)
        self.assertGreater(c6["metrics"]["hebbian_mean_l2_error"], 1.0)
        self.assertLess(c6["metrics"]["ridge_max_l2_error"], 1e-2)
        self.assertLess(c6["metrics"]["online_rls_vs_closed_form_diff"], 1e-9)

    def test_matched_active_parameters_and_zero_dead_gradients(self) -> None:
        ep = generate_m1_associative(batch_size=4, num_pairs=8, key_dim=12, value_dim=12, seed=13)
        in_dim = ep.raw_write_tokens.shape[-1]  # 24
        out_dim = 12

        active_counts = {}
        for op_name in (
            "softmax_attention",
            "tied_kv_attention",
            "linear_attention",
            "delta_rule",
            "gated_delta_rule",
            "decoupled_erase_write",
        ):
            with self.subTest(op_name=op_name):
                extra = {}
                if op_name == "gated_delta_rule":
                    extra["learnable"] = False
                elif op_name == "decoupled_erase_write":
                    extra["learnable_erase"] = True
                op = build_operator(op_name, key_dim=12, value_dim=12, **extra)
                model = build_matched_e2e_model(
                    input_dim=in_dim,
                    output_dim=out_dim,
                    memory_operator=op,
                    base_hidden_dim=32,
                )
                n_total = model.count_parameters()
                n_active = model.count_active_parameters()
                self.assertEqual(n_total, n_active)
                active_counts[op_name] = n_active

                # Tied KV must have key_encoder is None (no dead parameters!)
                if op_name == "tied_kv_attention":
                    self.assertIsNone(model.key_encoder)

                preds, cost = model(ep)
                self.assertEqual(tuple(preds.shape), (4, 8, out_dim))
                self.assertGreater(cost.state_floats, 0)

                loss = (preds - ep.query_targets).pow(2).mean()
                loss.backward()

                # EVERY trainable parameter in the model must receive a finite non-zero gradient!
                for pname, p in model.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, f"Dead parameter {pname} in {op_name}")
                        self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {pname}")
                        self.assertGreater(
                            float(p.grad.abs().sum().item()),
                            0.0,
                            f"Zero gradient for {pname} in {op_name}",
                        )

        # Active parameters matched within 3% across all decoupled + tied-KV + learnable-erase operators
        ref = active_counts["softmax_attention"]
        for name, cnt in active_counts.items():
            rel_diff = abs(cnt - ref) / float(ref)
            self.assertLess(rel_diff, 0.03, f"Active param mismatch for {name}: {cnt} vs {ref}")


if __name__ == "__main__":
    unittest.main()
