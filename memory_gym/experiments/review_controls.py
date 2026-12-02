"""Reproduce the commitment, inference, and temporal controls from the reviews."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from memory_gym.device import resolve_device, synchronize
from memory_gym.experiments.commitment_control import run_commitment_control
from memory_gym.experiments.profile_inference import run_profile_diagnostic
from memory_gym.experiments.temporal_revision import run_temporal_revision


def run_review_controls(device: torch.device, *, seed_count: int, batch_size: int) -> dict:
    """Run paired review controls with disjoint task-level summaries."""
    start = perf_counter()
    kwargs = {"seed_count": seed_count, "batch_size": batch_size}
    commitment = run_commitment_control(device, **kwargs)
    profile = run_profile_diagnostic(device, **kwargs)
    temporal = run_temporal_revision(device, **kwargs)
    synchronize(device)
    return {
        "meta": {
            "device": str(device),
            "torch": torch.__version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "mps_cpu_fallback": "0" if device.type == "mps" else None,
            "seed_count": seed_count,
            "batch_size": batch_size,
            "runtime_seconds_before_cpu_reference": perf_counter() - start,
        },
        "commitment": commitment,
        "profile_inference": profile,
        "temporal_revision": temporal,
    }


def _compare_cpu(result: dict, reference: dict) -> dict:
    # Compare the scored results and accounting. Timing and backend identifiers
    # are deliberately different observations on the two devices.
    gaps: dict[str, float] = {}

    def compare(actual, expected, path: str) -> None:
        if isinstance(actual, dict) and isinstance(expected, dict):
            if actual.keys() != expected.keys():
                raise AssertionError(f"CPU and accelerator fields differ at {path}.")
            for key in actual:
                if key in {"device", "backend", "utc_timestamp"} or key.endswith(("_ms", "_seconds")):
                    continue
                compare(actual[key], expected[key], f"{path}.{key}")
            return
        if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                compare(a, b, f"{path}[{i}]")
            return
        if type(actual) in (int, float) and type(expected) in (int, float):
            gap = abs(actual - expected)
            if not math.isclose(actual, expected, rel_tol=0.002, abs_tol=0.0005):
                raise AssertionError(f"CPU and accelerator disagree at {path}: {actual} vs {expected}.")
            gaps[path] = float(gap)
        elif actual != expected:
            raise AssertionError(f"CPU and accelerator disagree at {path}: {actual!r} vs {expected!r}.")

    controls = {}
    for name in ("commitment", "profile_inference", "temporal_revision"):
        gaps.clear()
        compare(result[name], reference[name], name)
        worst = max(gaps, key=gaps.get)
        controls[name] = {"max_absolute_gap": gaps[worst], "field": worst, "compared_numbers": len(gaps)}
    return {
        "absolute_tolerance": 0.0005,
        "relative_tolerance": 0.002,
        "controls": controls,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed-count", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--output", type=Path, help="Write JSON results to this path.")
    args = parser.parse_args(argv)
    if args.seed_count < 2 or args.batch_size < 1:
        parser.error("Use at least two seeds and a positive batch size.")
    device = resolve_device(args.device)
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("Disable MPS CPU fallback for this study.")

    kwargs = {"seed_count": args.seed_count, "batch_size": args.batch_size}
    results = run_review_controls(device, **kwargs)
    if args.verify_cpu and device.type != "cpu":
        results["cpu_reference"] = _compare_cpu(results, run_review_controls(torch.device("cpu"), **kwargs))

    output = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
        print(f"Review controls on {device} → {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
