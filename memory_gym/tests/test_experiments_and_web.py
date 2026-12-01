"""Unit tests for MemoryGym v2 + Phase 05 experiment pipeline, scientific audit, and FastAPI web server."""

from __future__ import annotations

import asyncio
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest import mock

from memory_gym.experiments import run_full_suite
from memory_gym.tasks import compute_pareto_frontier
from memory_gym.web import server as web_server

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "results" / "benchmark_results.json"
REPORT_MD = REPO_ROOT / "results" / "report.md"
WEB_DIR = REPO_ROOT / "web"


def _assert_all_finite(tc: unittest.TestCase, obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        tc.assertTrue(math.isfinite(obj), f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(tc, v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(tc, v, f"{path}[{i}]")


def _asgi_get(app: Any, path: str) -> Tuple[int, Dict[str, str], bytes]:
    """Invoke a FastAPI/Starlette ASGI app directly without external HTTP test clients."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [],
        "server": ("127.0.0.1", 8765),
        "client": ("127.0.0.1", 50000),
    }

    async def _call() -> Tuple[int, Dict[str, str], bytes]:
        status = 0
        headers: Dict[str, str] = {}
        body_chunks = []
        sent_request = False
        response_complete = asyncio.Event()

        async def receive() -> Dict[str, Any]:
            nonlocal sent_request
            if not sent_request:
                sent_request = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await response_complete.wait()
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status, headers
            if message["type"] == "http.response.start":
                status = int(message["status"])
                headers = {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            elif message["type"] == "http.response.body":
                body_chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    response_complete.set()

        await app(scope, receive, send)
        return status, headers, b"".join(body_chunks)

    return asyncio.run(_call())


class TestBenchmarkResultsAndPipeline(unittest.TestCase):
    def _validate_benchmark_payload(self, data: Dict[str, Any]) -> None:
        # Top-level v2 + Phase 05 schema contract
        expected_top = {
            "meta",
            "phase02_theory",
            "phase03_track1",
            "phase03_track2",
            "phase04_structural_episodic",
            "phase05_frontier",
        }
        self.assertTrue(expected_top.issubset(set(data.keys())))
        _assert_all_finite(self, data)

        # Meta fields
        meta = data["meta"]
        for k in ("timestamp", "python_version", "torch_version", "device", "device_info", "seeds", "runtime_seconds"):
            self.assertIn(k, meta)
        self.assertGreater(float(meta["runtime_seconds"]), 0.0)

        # Phase 02 theory checks: 6/6 including ridge_regression_whitening
        p2 = data["phase02_theory"]
        self.assertEqual(len(p2), 6)
        p2_names = {c["name"] for c in p2}
        self.assertIn("ridge_regression_whitening", p2_names)
        for chk in p2:
            for k in ("name", "passed", "summary", "metrics"):
                self.assertIn(k, chk)
            self.assertTrue(chk["passed"], f"Theory check failed: {chk['name']}")

        # Phase 03 Track 1 sweeps (all 8 v2 sweeps)
        t1 = data["phase03_track1"]
        expected_t1 = {
            "m1_capacity",
            "m1_shannon_cliff",
            "m1_correlation",
            "m5_editing",
            "m3_compression",
            "m2_completion",
            "m7_temporal",
            "m6_compositional",
        }
        self.assertEqual(set(t1.keys()), expected_t1)

        def check_sweep_rows(rows: list, label: str) -> None:
            self.assertGreater(len(rows), 0, f"Empty sweep: {label}")
            for r in rows:
                for req in (
                    "operator",
                    "x_value",
                    "x_name",
                    "metrics_mean",
                    "metrics_std",
                    "state_bytes",
                    "total_flops",
                ):
                    self.assertIn(req, r, f"{label} missing {req}")
                self.assertGreater(float(r["state_bytes"]), 0.0)
                self.assertGreater(float(r["total_flops"]), 0.0)

                mm = r["metrics_mean"]
                ms = r["metrics_std"]
                for mk, sv in ms.items():
                    self.assertGreaterEqual(float(sv), 0.0, f"Negative std for {label}.{mk}")

                # Honest Shannon bounds (MI and RD)
                if "recoverable_bits" in mm and "source_entropy_bits" in mm:
                    se = float(mm["source_entropy_bits"])
                    self.assertGreaterEqual(float(mm["recoverable_bits"]), -1e-9)
                    self.assertLessEqual(float(mm["recoverable_bits"]), se + 1e-6)
                if "recoverable_bits_rd" in mm and "source_entropy_bits" in mm:
                    se = float(mm["source_entropy_bits"])
                    self.assertGreaterEqual(float(mm["recoverable_bits_rd"]), -1e-9)
                    self.assertLessEqual(float(mm["recoverable_bits_rd"]), se + 1e-6)
                if "eta_memory" in mm:
                    self.assertGreaterEqual(float(mm["eta_memory"]), 0.0)

        for sweep_name, rows in t1.items():
            check_sweep_rows(rows, f"phase03_track1.{sweep_name}")

        # True Shannon Cliff physical wall: I(V; V_hat | K) <= min(state_bits, H(V|K))
        for r in t1["m1_shannon_cliff"]:
            mm = r["metrics_mean"]
            self.assertLessEqual(
                float(mm["recoverable_bits"]),
                min(float(mm["state_bits"]), float(mm["source_entropy_bits"])) + 1e-4,
            )

        # Phase 03 Track 2 matched active parameters & compute (all 3 tasks)
        t2 = data["phase03_track2"]
        self.assertEqual(set(t2.keys()), {"m1_e2e", "m5_e2e", "m5_e2e_timestamped"})
        for task_key, rows in t2.items():
            self.assertGreaterEqual(len(rows), 5)
            active_counts = []
            train_steps = set()
            for r in rows:
                for req in (
                    "operator",
                    "param_count",
                    "train_steps",
                    "track1_ref",
                    "track2_mean",
                    "track2_std",
                    "state_bytes",
                ):
                    self.assertIn(req, r, f"track2.{task_key} missing {req}")
                active = int(r.get("active_param_count", r["param_count"]))
                active_counts.append(active)
                train_steps.add(int(r["train_steps"]))
                self.assertGreater(active, 0)
                self.assertGreater(int(r["train_steps"]), 0)
                for mk, sv in r["track2_std"].items():
                    self.assertGreaterEqual(float(sv), 0.0, f"Negative Track 2 std for {mk}")
                t2m = r["track2_mean"]
                self.assertGreaterEqual(float(t2m["recoverable_bits"]), -1e-9)
                self.assertLessEqual(
                    float(t2m["recoverable_bits"]), float(t2m["source_entropy_bits"]) + 1e-6
                )
            spread = (max(active_counts) - min(active_counts)) / float(max(min(active_counts), 1))
            self.assertLess(
                spread,
                0.02,
                f"Track 2 {task_key} active param spread > 2%: {active_counts}",
            )
            self.assertEqual(
                len(train_steps), 1, f"Track 2 {task_key} train steps not matched: {train_steps}"
            )

        # Phase 04 Structural + Episodic, 6-Way Ablation & Pareto
        p4 = data["phase04_structural_episodic"]
        self.assertEqual(
            set(p4.keys()),
            {"exception_sweep", "world_comparison", "ablation_m4", "pareto_m1", "pareto_m4"},
        )
        check_sweep_rows(p4["exception_sweep"], "phase04.exception_sweep")
        check_sweep_rows(p4["world_comparison"], "phase04.world_comparison")
        check_sweep_rows(p4["ablation_m4"], "phase04.ablation_m4")
        self.assertEqual(len(p4["ablation_m4"]), 6)

        for p_key, y_key, max_y in (
            ("pareto_m1", "recoverable_bits", True),
            ("pareto_m4", "unseen_ood_mse", False),
        ):
            bundle = p4[p_key]
            self.assertIn("points", bundle)
            self.assertIn("frontier", bundle)
            self.assertGreater(len(bundle["points"]), 0)
            self.assertGreater(len(bundle["frontier"]), 0)
            recomputed = compute_pareto_frontier(
                bundle["points"],
                x_key="state_bytes",
                y_key=y_key,
                minimize_x=True,
                maximize_y=max_y,
            )
            self.assertEqual(
                [p["operator"] for p in bundle["frontier"]],
                [p["operator"] for p in recomputed],
            )

        # Phase 05 Frontier Synthesis
        p5 = data["phase05_frontier"]
        self.assertEqual(
            set(p5.keys()),
            {"nonlinear_worlds", "m8_rule_shift", "amortized_compute", "information_bottleneck"},
        )
        check_sweep_rows(p5["nonlinear_worlds"], "phase05.nonlinear_worlds")
        check_sweep_rows(p5["m8_rule_shift"], "phase05.m8_rule_shift")
        check_sweep_rows(p5["amortized_compute"], "phase05.amortized_compute")
        self.assertGreater(len(p5["information_bottleneck"]), 0)
        for row in p5["information_bottleneck"]:
            for k in (
                "operator",
                "world",
                "state_bits",
                "ib_history_bits",
                "ib_predictive_bits",
                "ib_compression_ratio",
                "unseen_ood_mse",
            ):
                self.assertIn(k, row)
            self.assertGreaterEqual(float(row["ib_history_bits"]), 0.0)
            self.assertGreaterEqual(float(row["ib_predictive_bits"]), 0.0)

        # Amortized compute scaling: softmax O(T) query FLOPs strictly grow with T,
        # while compiled O(1) operators remain constant across T.
        sm_ac = sorted(
            [r for r in p5["amortized_compute"] if r["operator"] == "softmax_attention"],
            key=lambda r: int(r["x_value"]),
        )
        self.assertGreater(sm_ac[-1]["read_flops_per_query"], 4.0 * sm_ac[0]["read_flops_per_query"])
        for compiled_op in ("online_ridge_regression", "delta_bias"):
            c_rows = [r for r in p5["amortized_compute"] if r["operator"] == compiled_op]
            c_flops = {round(float(r["read_flops_per_query"]), 3) for r in c_rows}
            self.assertEqual(len(c_flops), 1, f"{compiled_op} query FLOPs not O(1): {c_flops}")

    def test_saved_benchmark_results_and_report_audit(self) -> None:
        self.assertTrue(RESULTS_JSON.is_file(), f"Missing {RESULTS_JSON}")
        self.assertTrue(REPORT_MD.is_file(), f"Missing {REPORT_MD}")

        data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self._validate_benchmark_payload(data)

        # Full multi-seed run persisted
        self.assertFalse(data["meta"].get("quick_mode", True))
        self.assertGreaterEqual(len(data["meta"]["seeds"]), 5)

        # Independent scientific & cross-check audit against report.md
        # 1. Calibration-illusion audit on M1 N=32: linear_attention has RD ~ 0 but MI > 100 bits
        m1_n32_lin = next(
            r for r in data["phase03_track1"]["m1_capacity"]
            if r["operator"] == "linear_attention" and int(r["x_value"]) == 32
        )
        self.assertLess(m1_n32_lin["metrics_mean"]["recoverable_bits_rd"], 1.0)
        self.assertGreater(m1_n32_lin["metrics_mean"]["recoverable_bits_mi"], 100.0)

        # 2. Correlation whitening at rho=0.9: online_ridge_regression > 95% vs delta_rule < 20%
        m1_c90 = {
            r["operator"]: r["metrics_mean"]["recall_acc"]
            for r in data["phase03_track1"]["m1_correlation"]
            if abs(float(r["x_value"]) - 0.9) < 1e-6
        }
        self.assertGreater(m1_c90["online_ridge_regression"], 0.95)
        self.assertGreater(m1_c90["decoupled_erase_write"], 0.90)
        self.assertLess(m1_c90["delta_rule"], 0.20)

        # 3. M3 honest extrapolation ladder: periodic > hierarchical > uniform_random (~chance 1/8)
        m3_sm = {
            r["x_value"]: r["metrics_mean"]["future_extrap_acc"]
            for r in data["phase03_track1"]["m3_compression"]
            if r["operator"] == "softmax_attention"
        }
        self.assertGreater(m3_sm["periodic"], 0.95)
        self.assertGreater(m3_sm["hierarchical"], 0.50)
        self.assertLess(m3_sm["uniform_random"], 0.25)

        # 4. Track 2 timestamped control closes editing gap for softmax_attention
        m5_blind_sm = next(
            r for r in data["phase03_track2"]["m5_e2e"] if r["operator"] == "softmax_attention"
        )
        m5_ts_sm = next(
            r for r in data["phase03_track2"]["m5_e2e_timestamped"] if r["operator"] == "softmax_attention"
        )
        self.assertGreater(
            m5_ts_sm["track2_mean"]["edited_acc"],
            m5_blind_sm["track2_mean"]["edited_acc"] + 0.15,
        )

        # 5. Phase 04 6-way ablation cleanly isolates mechanisms
        abl = {r["operator"]: r["metrics_mean"] for r in data["phase04_structural_episodic"]["ablation_m4"]}
        self.assertLess(abl["structural_episodic"]["unseen_ood_mse"], 0.05)
        self.assertLess(abl["structural_episodic"]["seen_exception_mse"], 0.03)
        self.assertGreater(abl["rls_only"]["seen_exception_mse"], 5.0 * abl["structural_episodic"]["seen_exception_mse"])
        self.assertGreater(abl["rls_slots_no_huber"]["unseen_ood_mse"], 3.0 * abl["structural_episodic"]["unseen_ood_mse"])
        self.assertGreater(abl["rls_huber_no_drift"]["seen_exception_mse"], 3.0 * abl["structural_episodic"]["seen_exception_mse"])

        # 6. Phase 05 M8 linear rule-shift: online_ridge_forgetting crushes softmax_attention
        m8_lin = {
            r["operator"]: r["metrics_mean"]
            for r in data["phase05_frontier"]["m8_rule_shift"]
            if r["x_value"] == "linear"
        }
        self.assertLess(m8_lin["online_ridge_forgetting"]["new_rule_ood_mse"], 0.05)
        self.assertLess(
            m8_lin["online_ridge_forgetting"]["new_rule_ood_mse"],
            0.15 * m8_lin["softmax_attention"]["new_rule_ood_mse"],
        )

        # 7. Verify report.md content matches JSON headline figures & zero NaN/Inf text leaks
        report_text = REPORT_MD.read_text(encoding="utf-8")
        self.assertIn("6/6", report_text)
        self.assertIn("Phase 02", report_text)
        self.assertIn("Phase 03A", report_text)
        self.assertIn("Phase 03B", report_text)
        self.assertIn("Phase 04", report_text)
        self.assertIn("Phase 05", report_text)
        self.assertIn("ridge_regression_whitening", report_text)
        self.assertIn(f"{m1_n32_lin['metrics_mean']['recoverable_bits_mi']:.1f}", report_text)
        self.assertIn(f"{abl['structural_episodic']['unseen_ood_mse']:.4f}", report_text)
        self.assertIn(f"{m8_lin['online_ridge_forgetting']['new_rule_ood_mse']:.4f}", report_text)
        self.assertNotRegex(report_text, r"\bNaN\b|\bInf\b")

    def test_quick_experiment_suite_execution(self) -> None:
        quick_data = run_full_suite(quick=True, device="cpu")
        self._validate_benchmark_payload(quick_data)


class TestFastAPIWebServer(unittest.TestCase):
    def test_endpoints_ready_state(self) -> None:
        status, headers, body = _asgi_get(web_server.app, "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("content-type", ""))
        html = body.decode("utf-8")
        self.assertIn("MemoryGym", html)
        self.assertIn("/app.js", html)
        self.assertIn("/styles.css", html)
        self.assertIn("tab-phase05", html)

        for path, mime in (("/styles.css", "text/css"), ("/app.js", "javascript")):
            st, hdrs, raw = _asgi_get(web_server.app, path)
            self.assertEqual(st, 200)
            self.assertIn(mime, hdrs.get("content-type", ""))
            self.assertGreater(len(raw), 100)

        status, _, body = _asgi_get(web_server.app, "/api/health")
        self.assertEqual(status, 200)
        health = json.loads(body.decode("utf-8"))
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["has_results"])

        status, _, body = _asgi_get(web_server.app, "/api/results")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["status"], "ready")
        self.assertIsInstance(payload["data"], dict)
        for key in (
            "phase02_theory",
            "phase03_track1",
            "phase03_track2",
            "phase04_structural_episodic",
            "phase05_frontier",
        ):
            self.assertIn(key, payload["data"])
        self.assertEqual(len(payload["data"]["phase02_theory"]), 6)

    def test_endpoints_pending_fallback_when_results_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "nonexistent_results.json"
            with mock.patch.object(web_server, "RESULTS_PATH", missing_path):
                st_h, _, body_h = _asgi_get(web_server.app, "/api/health")
                self.assertEqual(st_h, 200)
                self.assertEqual(json.loads(body_h.decode("utf-8")), {"status": "ok", "has_results": False})

                st_r, _, body_r = _asgi_get(web_server.app, "/api/results")
                self.assertEqual(st_r, 200)
                self.assertEqual(json.loads(body_r.decode("utf-8")), {"status": "pending", "data": None})

    def test_dashboard_dom_ids_v2_labs_tab5_and_offline_assets(self) -> None:
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")

        html_ids = set(re.findall(r'id="([^"]+)"', html))
        js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js))
        js_seg_ids = set(re.findall(r'wireSegmented\("([^"]+)"', js))
        for pair in re.findall(r'render(?:Line|GroupedBar)Chart\("([^"]+)",\s*(?:"([^"]+)"|null)', js):
            for item in pair:
                if item:
                    js_ids.add(item)

        missing = (js_ids | js_seg_ids) - html_ids
        self.assertEqual(missing, set(), f"DOM IDs referenced in app.js missing from index.html: {missing}")

        # Verify v2 interactive widgets (Lab 1.5, Lab 1.6, Pareto log toggle, Tab 5) are present
        for required_id in ("lab5-svg", "lab6-svg", "pareto-yscale", "tab-phase05"):
            self.assertIn(required_id, html_ids, f"Missing expected v2 DOM id: {required_id}")

        # Verify 100% offline (zero external CDN URLs other than SVG XML namespace)
        for fname, text in (("index.html", html), ("app.js", js), ("styles.css", css)):
            urls = [u for u in re.findall(r"https?://[^\s\"'\)]+", text) if u != "http://www.w3.org/2000/svg"]
            self.assertEqual(urls, [], f"External URL found in {fname}: {urls}")


if __name__ == "__main__":
    unittest.main()
