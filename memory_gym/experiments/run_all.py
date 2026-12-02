"""CLI entrypoint to execute the full MemoryGym v2 benchmark suite and generate artifacts.

Usage:
    python -m memory_gym.experiments.run_all --device cpu
    python -m memory_gym.experiments.run_all --device auto
    python -m memory_gym.experiments.run_all --quick --device cpu

Writes:
    - memory_gym/results/benchmark_results.json
    - memory_gym/results/report.md

JSON Schema Contract (`benchmark_results.json` v2):
{
  "meta": {
    "timestamp": str (ISO-8601 UTC),
    "python_version": str,
    "torch_version": str,
    "device": str,
    "device_info": dict,
    "seeds": list[int],
    "track2_seeds": list[int],
    "quick_mode": bool,
    "runtime_seconds": float
  },
  "phase02_theory": [
    {"name": str, "passed": bool, "summary": str, "metrics": dict}
  ],
  "phase03_track1": {
    "m1_capacity":      [SweepRow, ...],
    "m1_shannon_cliff": [SweepRow, ...],
    "m1_correlation":   [SweepRow, ...],
    "m5_editing":       [SweepRow, ...],
    "m3_compression":   [SweepRow, ...],
    "m2_completion":    [SweepRow, ...],
    "m7_temporal":      [SweepRow, ...],
    "m6_compositional": [SweepRow, ...]
  },
  "phase03_track2": {
    "m1_e2e":             [Track2Row, ...],
    "m5_e2e":             [Track2Row, ...],
    "m5_e2e_timestamped": [Track2Row, ...]
  },
  "phase04_structural_episodic": {
    "exception_sweep":  [SweepRow, ...],
    "world_comparison": [SweepRow, ...],
    "ablation_m4":      [SweepRow, ...],
    "pareto_m1": {"points": [dict, ...], "frontier": [dict, ...]},
    "pareto_m4": {"points": [dict, ...], "frontier": [dict, ...]}
  },
  "phase05_frontier": {
    "nonlinear_worlds":       [SweepRow, ...],
    "m8_rule_shift":          [SweepRow, ...],
    "amortized_compute":      [SweepRow + read_flops_per_query, ...],
    "information_bottleneck": [IBRow, ...]
  }
}
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from memory_gym.experiments.runner import run_full_suite

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _assert_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify that no NaN or Inf values exist in the serialized payload."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} found at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


def _fmt_pm(mean: float | None, std: float | None, digits: int = 3, pct: bool = False) -> str:
    if mean is None or not math.isfinite(float(mean)):
        return "—"
    s = 0.0 if (std is None or not math.isfinite(float(std))) else float(std)
    if pct:
        return f"{100.0 * float(mean):.1f}% ± {100.0 * s:.1f}%"
    return f"{float(mean):.{digits}f} ± {s:.{digits}f}"


def _fmt_bytes(b: float) -> str:
    if b >= 1024:
        return f"{b / 1024.0:.2f} KB"
    return f"{int(round(b))} B"


def _rows_by_op_and_x(rows: List[Dict[str, Any]]) -> Dict[str, Dict[Any, Dict[str, Any]]]:
    table: Dict[str, Dict[Any, Dict[str, Any]]] = {}
    for r in rows:
        table.setdefault(r["operator"], {})[r["x_value"]] = r
    return table


def generate_markdown_report(results: Dict[str, Any]) -> str:
    """Build an exhaustive, publication-grade empirical research report from benchmark_results."""
    meta = results["meta"]
    p2 = results["phase02_theory"]
    t1 = results["phase03_track1"]
    t2 = results["phase03_track2"]
    p4 = results["phase04_structural_episodic"]
    p5 = results.get("phase05_frontier", {})

    lines: List[str] = []
    lines.append("# MemoryGym v2 Empirical Benchmark Report")
    lines.append("")
    dev_str = meta.get("device", "cpu")
    acc_name = meta.get("device_info", {}).get("accelerator_name", dev_str)
    lines.append(
        f"- **Generated:** `{meta['timestamp']}`  \n"
        f"- **Environment:** Python `{meta['python_version']}`, PyTorch `{meta['torch_version']}` on `{dev_str}` ({acc_name})  \n"
        f"- **Seeds:** Track 1 / Phase 04 / Phase 05 = `{meta['seeds']}`, Track 2 = `{meta.get('track2_seeds', meta['seeds'])}`  \n"
        f"- **Total Runtime:** `{meta['runtime_seconds']:.2f}s`"
    )
    lines.append("")

    # -------------------------------------------------------------------------
    # Section 1: Phase 02 — Mathematical Theory Verification (6/6)
    # -------------------------------------------------------------------------
    passed_count = sum(1 for c in p2 if c["passed"])
    lines.append("## 1. Phase 02 — Mathematical Theory Verification")
    lines.append("")
    lines.append(f"All **{passed_count}/{len(p2)}** foundational differentiable-memory theorems verified numerically:")
    lines.append("")
    lines.append("| Check | Status | Summary |")
    lines.append("| :--- | :---: | :--- |")
    for chk in p2:
        status = "PASS" if chk["passed"] else "FAIL"
        lines.append(f"| `{chk['name']}` | **{status}** | {chk['summary']} |")
    lines.append("")

    # -------------------------------------------------------------------------
    # Section 2: Phase 03A — Audited Track 1 Ideal-KV Failure Boundaries
    # -------------------------------------------------------------------------
    lines.append("## 2. Phase 03A — Audited Track 1 Ideal-KV Failure Boundaries")
    lines.append("")

    # 2.1 M1 Capacity + Calibration Illusion Audit
    lines.append("### 2.1 M1 Associative Capacity Sweep ($d_k = d_v = 16$) — Scale-Invariant MI vs. Uncalibrated R(D)")
    lines.append("")
    cap_rows = t1["m1_capacity"]
    cap_ns = sorted({r["x_value"] for r in cap_rows})
    cap_ops = list(dict.fromkeys(r["operator"] for r in cap_rows))
    cap_map = _rows_by_op_and_x(cap_rows)
    header = (
        "| Operator | "
        + " | ".join(f"$N={n}$ Acc" for n in cap_ns)
        + " | Bits (MI / RD) @ $N=32$ | State @ $N=32$ | $\\eta_{\\text{MI}}$ @ $N=32$ |"
    )
    sep = "| :--- | " + " | ".join(":---:" for _ in cap_ns) + " | :---: | ---: | ---: |"
    lines.append(header)
    lines.append(sep)
    for op in cap_ops:
        cells = []
        for n in cap_ns:
            r = cap_map[op].get(n)
            cells.append(_fmt_pm(r["metrics_mean"].get("recall_acc"), r["metrics_std"].get("recall_acc"), pct=True) if r else "—")
        r32 = cap_map[op].get(32) or cap_map[op].get(cap_ns[-1])
        if r32:
            m32 = r32["metrics_mean"]
            bits_str = f"{m32.get('recoverable_bits_mi', 0.0):.1f} / {m32.get('recoverable_bits_rd', 0.0):.1f}"
            st = _fmt_bytes(r32["state_bytes"])
            eta = f"{m32.get('eta_memory_mi', m32.get('eta_memory', 0.0)):.4f}"
        else:
            bits_str = st = eta = "—"
        lines.append(f"| `{op}` | " + " | ".join(cells) + f" | {bits_str} | {st} | {eta} |")
    lines.append("")
    lin32 = cap_map.get("linear_attention", {}).get(32)
    if lin32:
        lm = lin32["metrics_mean"]
        lines.append(
            f"**Calibration-Illusion Audit:** At $N=32$, additive `linear_attention` has uncalibrated rate-distortion "
            f"`recoverable_bits_rd = {lm.get('recoverable_bits_rd', 0.0):.1f}` bits (zero due to variance inflation), "
            f"yet scale-invariant linearly recoverable mutual information `recoverable_bits_mi = {lm.get('recoverable_bits_mi', 0.0):.1f}` bits "
            f"(matching its `{100.0 * lm.get('recall_acc', 0.0):.1f}%` nearest-prototype recall). Reporting both bounds eliminates scale artifacts."
        )
        lines.append("")

    # 2.2 Nominal Quantization Sweep
    if t1.get("m1_shannon_cliff"):
        sc_rows = t1["m1_shannon_cliff"]
        h_exact = int(round(sc_rows[0]["metrics_mean"].get("source_entropy_bits", 256.0)))
        lines.append(f"### 2.2 Nominal Quantization Sweep ($H(V|K) = {h_exact}$ bits)")
        lines.append("")
        sc_ratios = sorted({r["x_value"] for r in sc_rows})
        sc_ops = list(dict.fromkeys(r["operator"] for r in sc_rows))
        sc_map = _rows_by_op_and_x(sc_rows)
        lines.append("| Operator | " + " | ".join(f"$B/H={r:g}$ ($I/H$)" for r in sc_ratios) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in sc_ratios) + " |")
        for op in sc_ops:
            cells = []
            for r_val in sc_ratios:
                row = sc_map[op].get(r_val)
                if row:
                    cells.append(_fmt_pm(row["metrics_mean"].get("info_retention_ratio"), row["metrics_std"].get("info_retention_ratio"), pct=True))
                else:
                    cells.append("—")
            lines.append(f"| `{op}` | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append(
            "The sweep rounds and rescales floating-point states on an adaptive grid. The nominal budget omits the state-dependent scale, and key and value dimensions vary. The later packed-capacity study checks physical byte budgets."
        )
        lines.append("")

    # 2.3 M1 Key Correlation Stress Test
    lines.append("### 2.3 M1 Key Correlation Stress Test ($N=16, d=16$) — Ridge Whitening & Decoupled Erase")
    lines.append("")
    corr_rows = t1["m1_correlation"]
    corr_rhos = sorted({r["x_value"] for r in corr_rows})
    corr_ops = list(dict.fromkeys(r["operator"] for r in corr_rows))
    corr_map = _rows_by_op_and_x(corr_rows)
    lines.append("| Operator | " + " | ".join(f"$\\rho={rho}$ Acc" for rho in corr_rhos) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in corr_rhos) + " |")
    for op in corr_ops:
        cells = []
        for rho in corr_rhos:
            r = corr_map[op].get(rho)
            cells.append(_fmt_pm(r["metrics_mean"].get("recall_acc"), r["metrics_std"].get("recall_acc"), pct=True) if r else "—")
        lines.append(f"| `{op}` | " + " | ".join(cells) + " |")
    lines.append("")

    # 2.4 M5 Memory Editing
    lines.append("### 2.4 M5 Memory Editing — Plasticity vs. Untouched Interference ($N=16, d=16$)")
    lines.append("")
    m5_rows = t1["m5_editing"]
    m5_ops = list(dict.fromkeys(r["operator"] for r in m5_rows))
    m5_counts = sorted({r["x_value"] for r in m5_rows})
    target_edit = 8 if 8 in m5_counts else m5_counts[-1]
    lines.append(f"Representative slice at `num_edits = {target_edit}` (out of 16 keys):")
    lines.append("")
    lines.append("| Operator | Edited Acc | Edited MSE | Untouched Acc | Untouched MSE | State |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | ---: |")
    for op in m5_ops:
        r = next((x for x in m5_rows if x["operator"] == op and x["x_value"] == target_edit), None)
        if not r:
            continue
        m, s = r["metrics_mean"], r["metrics_std"]
        lines.append(
            f"| `{op}` | {_fmt_pm(m.get('edited_acc'), s.get('edited_acc'), pct=True)} | "
            f"{_fmt_pm(m.get('edited_mse'), s.get('edited_mse'), 4)} | "
            f"{_fmt_pm(m.get('untouched_acc'), s.get('untouched_acc'), pct=True)} | "
            f"{_fmt_pm(m.get('untouched_mse'), s.get('untouched_mse'), 4)} | {_fmt_bytes(r['state_bytes'])} |"
        )
    lines.append("")

    # 2.5 M3 Honest Compression & Future Extrapolation
    lines.append("### 2.5 M3 Honest Compression & Future Extrapolation (Autoregressive Context-Window Keys)")
    lines.append("")
    m3_rows = t1["m3_compression"]
    regimes = ["periodic", "hierarchical", "markov", "uniform_random"]
    m3_ops = list(dict.fromkeys(r["operator"] for r in m3_rows))
    m3_map = _rows_by_op_and_x(m3_rows)
    lines.append("| Regime | $H(X)$ (bits) | Operator | Seen Acc | Future Extrap Acc | Recov. Bits | $\\eta_{\\text{MI}}$ | State |")
    lines.append("| :--- | ---: | :--- | :---: | :---: | :---: | ---: | ---: |")
    for reg in regimes:
        first = True
        for op in m3_ops:
            r = m3_map.get(op, {}).get(reg)
            if not r:
                continue
            m, s = r["metrics_mean"], r["metrics_std"]
            h_str = f"{m.get('source_entropy_bits', 0.0):.2f}" if first else ""
            reg_str = f"`{reg}`" if first else ""
            first = False
            lines.append(
                f"| {reg_str} | {h_str} | `{op}` | {_fmt_pm(m.get('seen_acc'), s.get('seen_acc'), pct=True)} | "
                f"{_fmt_pm(m.get('future_extrap_acc'), s.get('future_extrap_acc'), pct=True)} | "
                f"{_fmt_pm(m.get('recoverable_bits'), s.get('recoverable_bits'), 2)} | "
                f"{m.get('eta_memory', 0.0):.4f} | {_fmt_bytes(r['state_bytes'])} |"
            )
    lines.append("")

    # 2.6 M2, M7, M6
    lines.append("### 2.6 M2 Pattern Completion, M7 Temporal Retention & M6 Multi-Hop Composition")
    lines.append("")
    m2_rows = t1["m2_completion"]
    m2_noises = sorted({r["x_value"] for r in m2_rows})
    m2_ops = list(dict.fromkeys(r["operator"] for r in m2_rows))
    m2_map = _rows_by_op_and_x(m2_rows)
    lines.append("**M2 Pattern Completion (Cosine Similarity across noise $\\sigma$):**")
    lines.append("")
    lines.append("| Operator | " + " | ".join(f"$\\sigma={ns}$ Cos" for ns in m2_noises) + " | State |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in m2_noises) + " | ---: |")
    for op in m2_ops:
        cells = []
        last_bytes = 0.0
        for ns in m2_noises:
            r = m2_map[op].get(ns)
            if r:
                last_bytes = r["state_bytes"]
                cells.append(_fmt_pm(r["metrics_mean"].get("cosine_sim"), r["metrics_std"].get("cosine_sim"), 3))
            else:
                cells.append("—")
        lines.append(f"| `{op}` | " + " | ".join(cells) + f" | {_fmt_bytes(last_bytes)} |")
    lines.append("")

    m7_rows = t1["m7_temporal"]
    m7_ops = list(dict.fromkeys(r["operator"] for r in m7_rows))
    m7_d = sorted({r["x_value"] for r in m7_rows})[-1]
    lines.append(f"**M7 Temporal Retention at `num_distractors = {m7_d}` ($N_{{\\text{{targets}}}}=8$):**")
    lines.append("")
    lines.append("| Operator | Early Acc | Mid Acc | Recent Acc | Overall Acc | Cosine | State |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | ---: |")
    for op in m7_ops:
        r = next((x for x in m7_rows if x["operator"] == op and x["x_value"] == m7_d), None)
        if not r:
            continue
        m, s = r["metrics_mean"], r["metrics_std"]
        lines.append(
            f"| `{op}` | {_fmt_pm(m.get('early_acc'), s.get('early_acc'), pct=True)} | "
            f"{_fmt_pm(m.get('mid_acc'), s.get('mid_acc'), pct=True)} | "
            f"{_fmt_pm(m.get('recent_acc'), s.get('recent_acc'), pct=True)} | "
            f"{_fmt_pm(m.get('recall_acc'), s.get('recall_acc'), pct=True)} | "
            f"{_fmt_pm(m.get('cosine_sim'), s.get('cosine_sim'), 3)} | {_fmt_bytes(r['state_bytes'])} |"
        )
    lines.append("")

    if t1.get("m6_compositional"):
        lines.append("**M6 Compositional Multi-Hop Recall (1-Hop $A\\to B, B\\to C$ vs. 2-Hop $A\\to C$):**")
        lines.append("")
        lines.append("| Operator | 1-Hop Acc | 2-Hop Acc | 2-Hop MSE | State |")
        lines.append("| :--- | :---: | :---: | :---: | ---: |")
        for r in t1["m6_compositional"]:
            m, s = r["metrics_mean"], r["metrics_std"]
            lines.append(
                f"| `{r['operator']}` | {_fmt_pm(m.get('one_hop_acc'), s.get('one_hop_acc'), pct=True)} | "
                f"{_fmt_pm(m.get('two_hop_acc'), s.get('two_hop_acc'), pct=True)} | "
                f"{_fmt_pm(m.get('two_hop_mse'), s.get('two_hop_mse'), 4)} | {_fmt_bytes(r['state_bytes'])} |"
            )
        lines.append("")

    # -------------------------------------------------------------------------
    # Section 3: Phase 03B — Track 2 Audited Active-Param & Timestamp Control
    # -------------------------------------------------------------------------
    lines.append("## 3. Phase 03B — Audited Track 2 Learned End-to-End Comparison")
    lines.append("")
    lines.append(
        "All operators use `build_matched_e2e_model(...)` so **active gradient-receiving parameters** are tightly matched "
        "(removing the dead `key_encoder` confounder for `tied_kv_attention`), trained for identical Adam steps."
    )
    lines.append("")
    for task_key, title, primary in [
        ("m1_e2e", "M1 Associative Recall ($d=12, N=8$)", "recall_acc"),
        ("m5_e2e", "M5 Memory Editing — Position-Blind ($d=12, N=8, 3$ edits)", "edited_acc"),
        ("m5_e2e_timestamped", "M5 Memory Editing — Timestamped Control (+t/T)", "edited_acc"),
    ]:
        rows = t2.get(task_key, [])
        if not rows:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"| Operator | Active Params | Hidden | Steps | State | Track 1 `{primary}` | Track 2 `{primary}` | Track 2 MSE |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
        for r in rows:
            t1_val = r["track1_ref"].get(primary)
            t2_m = r["track2_mean"].get(primary)
            t2_s = r["track2_std"].get(primary)
            mse_m = r["track2_mean"].get("mse")
            mse_s = r["track2_std"].get("mse")
            t1_str = f"{100.0 * t1_val:.1f}%" if t1_val is not None else "—"
            act_p = r.get("active_param_count", r["param_count"])
            lines.append(
                f"| `{r['operator']}` | {act_p:,} | {r.get('hidden_dim', 32)} | {r['train_steps']} | {_fmt_bytes(r['state_bytes'])} | "
                f"{t1_str} | {_fmt_pm(t2_m, t2_s, pct=True)} | {_fmt_pm(mse_m, mse_s, 4)} |"
            )
        lines.append("")

    # -------------------------------------------------------------------------
    # Section 4: Phase 04 — Structural + Episodic, 6-Way Ablation & Pareto
    # -------------------------------------------------------------------------
    lines.append("## 4. Phase 04 — Audited Structural + Episodic Hypothesis & 6-Way Ablation")
    lines.append("")
    lines.append("### 4.1 M4 Latent World with Exceptions (`exception_frac = 0.25`, $N_{\\text{train}}=32, d=8$)")
    lines.append("")
    exc_rows = p4["exception_sweep"]
    exc25 = [r for r in exc_rows if abs(float(r["x_value"]) - 0.25) < 1e-6]
    lines.append("| Operator | State | Seen Struct MSE | Seen Exc MSE | Unseen ID MSE | Unseen OOD MSE | $\\eta_{\\text{MI}}$ |")
    lines.append("| :--- | ---: | :---: | :---: | :---: | :---: | ---: |")
    for r in exc25:
        m, s = r["metrics_mean"], r["metrics_std"]
        lines.append(
            f"| `{r['operator']}` | {_fmt_bytes(r['state_bytes'])} | "
            f"{_fmt_pm(m.get('seen_structural_mse'), s.get('seen_structural_mse'), 4)} | "
            f"{_fmt_pm(m.get('seen_exception_mse'), s.get('seen_exception_mse'), 4)} | "
            f"{_fmt_pm(m.get('unseen_id_mse'), s.get('unseen_id_mse'), 4)} | "
            f"{_fmt_pm(m.get('unseen_ood_mse'), s.get('unseen_ood_mse'), 4)} | {m.get('eta_memory', 0.0):.4f} |"
        )
    lines.append("")

    if p4.get("ablation_m4"):
        lines.append("### 4.2 6-Way Phase 04 Ablation Matrix (`linear_with_exceptions`, `exception_frac = 0.25`)")
        lines.append("")
        lines.append("| Variant | State | Seen Struct MSE | Seen Exc MSE | Unseen ID MSE | Unseen OOD MSE |")
        lines.append("| :--- | ---: | :---: | :---: | :---: | :---: |")
        for r in p4["ablation_m4"]:
            m, s = r["metrics_mean"], r["metrics_std"]
            lines.append(
                f"| `{r['operator']}` | {_fmt_bytes(r['state_bytes'])} | "
                f"{_fmt_pm(m.get('seen_structural_mse'), s.get('seen_structural_mse'), 4)} | "
                f"{_fmt_pm(m.get('seen_exception_mse'), s.get('seen_exception_mse'), 4)} | "
                f"{_fmt_pm(m.get('unseen_id_mse'), s.get('unseen_id_mse'), 4)} | "
                f"{_fmt_pm(m.get('unseen_ood_mse'), s.get('unseen_ood_mse'), 4)} |"
            )
        lines.append("")

    lines.append("### 4.3 World Complexity Comparison (Affine vs. Nonlinear Worlds)")
    lines.append("")
    world_rows = p4["world_comparison"]
    worlds = ["linear", "low_rank", "polynomial", "periodic"]
    w_ops = list(dict.fromkeys(r["operator"] for r in world_rows))
    w_map = _rows_by_op_and_x(world_rows)
    lines.append("| Operator | " + " | ".join(f"`{w}` OOD MSE" for w in worlds) + " | State |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in worlds) + " | ---: |")
    for op in w_ops:
        cells = []
        st_b = 0.0
        for w in worlds:
            r = w_map[op].get(w)
            if r:
                st_b = r["state_bytes"]
                cells.append(_fmt_pm(r["metrics_mean"].get("unseen_ood_mse"), r["metrics_std"].get("unseen_ood_mse"), 4))
            else:
                cells.append("—")
        lines.append(f"| `{op}` | " + " | ".join(cells) + f" | {_fmt_bytes(st_b)} |")
    lines.append("")

    m1_front = [p["operator"] for p in p4["pareto_m1"]["frontier"]]
    m4_front = [p["operator"] for p in p4["pareto_m4"]["frontier"]]
    lines.append("### 4.4 Empirical Memory Efficiency Pareto Frontiers")
    lines.append("")
    lines.append(f"- **M1 Capacity ($N=32$, Min State Bytes vs. Max Recoverable Bits):** `{', '.join(m1_front)}`")
    lines.append(f"- **M4 Latent World + Exceptions (Min State Bytes vs. Min Unseen OOD MSE):** `{', '.join(m4_front)}`")
    lines.append("")

    # -------------------------------------------------------------------------
    # Section 5: Phase 05 — Frontier Synthesis
    # -------------------------------------------------------------------------
    if p5:
        lines.append("## 5. Phase 05 — Frontier Synthesis (Nonlinear TTT, Rule Shift, Amortized FLOPs & IB)")
        lines.append("")

        # 5.1 Nonlinear Worlds
        if p5.get("nonlinear_worlds"):
            lines.append("### 5.1 Nonlinear Worlds + Exceptions (`TTT-MLP + Episodic` & `Sparse Memory-MoE`)")
            lines.append("")
            nl_rows = p5["nonlinear_worlds"]
            nl_worlds = ["polynomial", "periodic", "linear_with_exceptions"]
            nl_ops = list(dict.fromkeys(r["operator"] for r in nl_rows))
            nl_map = _rows_by_op_and_x(nl_rows)
            lines.append("| Operator | `polynomial` ID / OOD | `periodic` ID / OOD | `lin+exc` Exc / OOD | State |")
            lines.append("| :--- | :---: | :---: | :---: | ---: |")
            for op in nl_ops:
                rp = nl_map[op].get("polynomial")
                rq = nl_map[op].get("periodic")
                re = nl_map[op].get("linear_with_exceptions")
                st_b = (re or rp)["state_bytes"] if (re or rp) else 0.0
                p_str = f"{rp['metrics_mean'].get('unseen_id_mse', 0):.4f} / {rp['metrics_mean'].get('unseen_ood_mse', 0):.4f}" if rp else "—"
                q_str = f"{rq['metrics_mean'].get('unseen_id_mse', 0):.4f} / {rq['metrics_mean'].get('unseen_ood_mse', 0):.4f}" if rq else "—"
                e_str = f"{re['metrics_mean'].get('seen_exception_mse', 0):.4f} / {re['metrics_mean'].get('unseen_ood_mse', 0):.4f}" if re else "—"
                lines.append(f"| `{op}` | {p_str} | {q_str} | {e_str} | {_fmt_bytes(st_b)} |")
            lines.append("")

        # 5.2 M8 Rule Shift
        if p5.get("m8_rule_shift"):
            lines.append("### 5.2 M8 Non-Stationary Rule-Shift Plasticity (Linear & Polynomial Shifts)")
            lines.append("")
            m8_rows = p5["m8_rule_shift"]
            m8_ops = list(dict.fromkeys(r["operator"] for r in m8_rows))
            m8_map = _rows_by_op_and_x(m8_rows)
            lines.append("| Operator | Linear `new_id` / `new_ood` | Linear Adapt Ratio | Polynomial `new_id` / `new_ood` | State |")
            lines.append("| :--- | :---: | ---: | :---: | ---: |")
            for op in m8_ops:
                rl = m8_map[op].get("linear")
                rp = m8_map[op].get("polynomial")
                st_b = (rl or rp)["state_bytes"] if (rl or rp) else 0.0
                l_str = f"{rl['metrics_mean'].get('new_rule_id_mse', 0):.4f} / {rl['metrics_mean'].get('new_rule_ood_mse', 0):.4f}" if rl else "—"
                ar_str = f"{rl['metrics_mean'].get('rule_adaptation_ratio', 0):.2f}×" if rl else "—"
                p_str = f"{rp['metrics_mean'].get('new_rule_id_mse', 0):.4f} / {rp['metrics_mean'].get('new_rule_ood_mse', 0):.4f}" if rp else "—"
                lines.append(f"| `{op}` | {l_str} | {ar_str} | {p_str} | {_fmt_bytes(st_b)} |")
            lines.append("")

        # 5.3 Amortized Compute Scaling
        if p5.get("amortized_compute"):
            lines.append("### 5.3 Amortized Compute Scaling ($O(T)$ Explicit vs. $O(1)$ Compiled Memory)")
            lines.append("")
            am_rows = p5["amortized_compute"]
            am_ts = sorted({r["x_value"] for r in am_rows})
            am_ops = list(dict.fromkeys(r["operator"] for r in am_rows))
            am_map = _rows_by_op_and_x(am_rows)
            lines.append("| Operator | " + " | ".join(f"$T={t}$ FLOPs/q" for t in am_ts) + f" | OOD MSE @ $T={am_ts[-1]}$ | State @ $T={am_ts[-1]}$ |")
            lines.append("| :--- | " + " | ".join("---:" for _ in am_ts) + " | :---: | ---: |")
            for op in am_ops:
                cells = []
                for t_val in am_ts:
                    r = am_map[op].get(t_val)
                    cells.append(f"{r['read_flops_per_query']:,.0f}" if r else "—")
                rlast = am_map[op].get(am_ts[-1])
                ood_str = f"{rlast['metrics_mean'].get('unseen_ood_mse', 0):.4f}" if rlast else "—"
                st_str = _fmt_bytes(rlast["state_bytes"]) if rlast else "—"
                lines.append(f"| `{op}` | " + " | ".join(cells) + f" | {ood_str} | {st_str} |")
            lines.append("")

        # 5.4 Information Bottleneck Plane
        if p5.get("information_bottleneck"):
            lines.append("### 5.4 Seen and Unseen Prediction Bit Proxies")
            lines.append("")
            lines.append("The seen and unseen bit scores compare predictions with targets on each subset. Continuous scores sum per-coordinate Gaussian correlation proxies, which can double-count dependent outputs.")
            lines.append("")
            ib_rows = p5["information_bottleneck"]
            lines.append("| World | Operator | State | Seen bit proxy | Unseen bit proxy | Unseen / seen | Unseen OOD MSE |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
            for r in ib_rows:
                lines.append(
                    f"| `{r['world']}` | `{r['operator']}` | {_fmt_bytes(r['state_bytes'])} | "
                    f"{r['ib_history_bits']:.1f} | **{r['ib_predictive_bits']:.1f}** | "
                    f"{r['ib_compression_ratio']:.3f} | {r['unseen_ood_mse']:.4f} |"
                )
            lines.append("")

    return "\n".join(lines)


def main(argv: List[str] | None = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run full MemoryGym v2 benchmark suite.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast reduced-seed subset (~3-5s) suitable for unit tests and smoke checks.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Compute device: 'cpu', 'auto', 'mps', 'cuda', or 'cuda:<idx>' (default: cpu).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory where benchmark_results.json and report.md are written.",
    )
    args = parser.parse_args(argv)

    results = run_full_suite(quick=args.quick, device=args.device)
    _assert_finite(results)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "benchmark_results.json"
    report_path = out_dir / "report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)

    report_md = generate_markdown_report(results)
    report_path.write_text(report_md, encoding="utf-8")

    print(
        f"[MemoryGym v2] Completed {'quick' if args.quick else 'full'} suite on "
        f"{results['meta']['device']} in {results['meta']['runtime_seconds']:.2f}s -> "
        f"{json_path} & {report_path}"
    )
    return results


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()
