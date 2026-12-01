"""Unit and cross-backend parity tests for MemoryGym generic device / accelerator support."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import torch

from memory_gym.device import (
    DEVICE_ENV_VAR,
    available_backends,
    default_dtype,
    empty_cache,
    get_device_info,
    is_backend_available,
    resolve_device,
    seed_everything,
    supports_float64,
    synchronize,
)
from memory_gym.experiments.runner import run_full_suite
from memory_gym.operators import EndToEndMemoryModel, build_operator
from memory_gym.tasks import evaluate_episode, generate_m1_associative, generate_m4_latent_world


class TestGenericDeviceAbstraction(unittest.TestCase):
    def test_cpu_always_available_and_auto_resolves(self) -> None:
        self.assertTrue(is_backend_available("cpu"))
        self.assertIn("cpu", available_backends())
        dev = resolve_device("auto")
        self.assertIsInstance(dev, torch.device)
        self.assertTrue(is_backend_available(dev))
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))

    def test_env_var_selection_and_invalid_device(self) -> None:
        with mock.patch.dict(os.environ, {DEVICE_ENV_VAR: "cpu"}):
            self.assertEqual(resolve_device(None), torch.device("cpu"))
        with self.assertRaises(ValueError):
            resolve_device("not_a_real_backend:99")

    def test_unavailable_accelerator_error_and_fallback(self) -> None:
        if not is_backend_available("cuda"):
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")
            fallback = resolve_device("cuda", allow_fallback=True)
            self.assertTrue(is_backend_available(fallback))
        if not is_backend_available("mps"):
            with self.assertRaises(RuntimeError):
                resolve_device("mps")
            fallback = resolve_device("mps", allow_fallback=True)
            self.assertTrue(is_backend_available(fallback))

    def test_float64_support_and_utility_helpers(self) -> None:
        self.assertTrue(supports_float64("cpu"))
        self.assertTrue(supports_float64("cuda"))
        self.assertFalse(supports_float64("mps"))
        self.assertEqual(default_dtype("mps", prefer_float64=True), torch.float32)
        self.assertEqual(default_dtype("cpu", prefer_float64=True), torch.float64)
        self.assertEqual(default_dtype("cpu", prefer_float64=False), torch.float32)

        dev = resolve_device("auto")
        seed_everything(42, device=dev)
        synchronize(dev)
        empty_cache(dev)

        info = get_device_info(dev)
        self.assertEqual(info["device"], str(dev))
        self.assertEqual(info["backend"], dev.type)
        self.assertIn("cpu", info["available_backends"])
        self.assertIsInstance(info["accelerator_name"], str)
        self.assertTrue(len(info["accelerator_name"]) > 0)

    def test_all_operators_and_e2e_on_active_device_match_cpu(self) -> None:
        dev = resolve_device("auto")
        ep_m1 = generate_m1_associative(batch_size=3, num_pairs=6, key_dim=8, value_dim=8, seed=11)
        ep_m4 = generate_m4_latent_world(
            batch_size=3,
            num_train=16,
            num_test_id=6,
            num_test_ood=6,
            key_dim=6,
            value_dim=6,
            world="linear_with_exceptions",
            exception_frac=0.25,
            seed=22,
        )

        op_names = [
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
        for name in op_names:
            ep = ep_m4 if (name.startswith("structural") or name in ("ttt_nonlinear_episodic", "sparse_memory_moe")) else ep_m1
            d_k, d_v = ep.metadata.key_dim, ep.metadata.value_dim
            op_cpu = build_operator(name, d_k, d_v)
            op_dev = build_operator(name, d_k, d_v).to(dev)
            ep_dev = ep.to(dev)

            with torch.no_grad():
                preds_cpu, _, cost_cpu = op_cpu.run_episode(ep.write_keys, ep.write_values, ep.query_keys)
                preds_dev, _, cost_dev = op_dev.run_episode(ep_dev.write_keys, ep_dev.write_values, ep_dev.query_keys)
                synchronize(dev)

            self.assertEqual(preds_dev.device.type, dev.type)
            self.assertEqual(cost_cpu.state_bits, cost_dev.state_bits)
            torch.testing.assert_close(preds_dev.cpu(), preds_cpu, atol=1e-4, rtol=1e-4)

            metrics_dev = evaluate_episode(preds_dev, ep_dev, cost_dev)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics_dev.values()))

        # Track 2 EndToEndMemoryModel forward + backward on active device
        for name in ("softmax_attention", "delta_rule", "gated_delta_rule"):
            seed_everything(7, device=dev)
            mem = build_operator(name, 8, 8)
            model = EndToEndMemoryModel(input_dim=16, output_dim=8, memory_operator=mem, hidden_dim=16).to(dev)
            ep_dev = ep_m1.to(dev)
            preds, cost = model(ep_dev)
            loss = torch.nn.functional.mse_loss(preds, ep_dev.query_targets)
            loss.backward()
            synchronize(dev)
            self.assertEqual(preds.device.type, dev.type)
            self.assertTrue(torch.isfinite(loss).item())
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(len(grads) > 0)
            self.assertTrue(all(g.device.type == dev.type for g in grads))

    def test_quick_suite_reports_device_metadata(self) -> None:
        dev = resolve_device("auto")
        res = run_full_suite(quick=True, device=dev)
        self.assertEqual(res["meta"]["device"], str(dev))
        self.assertIn("device_info", res["meta"])
        self.assertEqual(res["meta"]["device_info"]["device"], str(dev))
        self.assertEqual(res["meta"]["device_info"]["backend"], dev.type)


if __name__ == "__main__":
    unittest.main()
