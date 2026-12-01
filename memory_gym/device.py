"""Generic compute-device / hardware-accelerator abstraction for MemoryGym.

Supports automatic and explicit selection across PyTorch accelerator backends:
    - CUDA  (`cuda`, `cuda:0`, ...) — NVIDIA / AMD ROCm GPUs
    - MPS   (`mps`)                — Apple Silicon GPUs (Metal Performance Shaders)
    - XPU   (`xpu`, `xpu:0`, ...)  — Intel GPUs
    - CPU   (`cpu`)                — Universal fallback

Configuration priority when calling `resolve_device(requested)`:
    1. Explicit argument (if not None and not "auto")
    2. `MEMORY_GYM_DEVICE` environment variable (if argument is None)
    3. Auto-detection along `prefer=("cuda", "mps", "xpu", "cpu")`
"""

from __future__ import annotations

import os
import platform
from typing import Any, Dict, List, Sequence

import torch

DEFAULT_BACKEND_PRIORITY: tuple[str, ...] = ("cuda", "mps", "xpu", "cpu")
DEVICE_ENV_VAR = "MEMORY_GYM_DEVICE"


def _mps_built() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_built())


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and hasattr(xpu, "is_available") and xpu.is_available())


def is_backend_available(backend: str | torch.device) -> bool:
    """Return True if the specified PyTorch backend/device is currently usable."""
    dev = torch.device(backend) if isinstance(backend, str) else backend
    btype = dev.type.lower()
    if btype == "cpu":
        return True
    if btype == "cuda":
        if not torch.cuda.is_available():
            return False
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            return False
        return True
    if btype == "mps":
        return _mps_available()
    if btype == "xpu":
        if not _xpu_available():
            return False
        if dev.index is not None and hasattr(torch.xpu, "device_count"):
            if dev.index >= torch.xpu.device_count():
                return False
        return True
    return False


def available_backends(prefer: Sequence[str] = DEFAULT_BACKEND_PRIORITY) -> List[str]:
    """Return all currently usable backends in preference order."""
    return [b for b in prefer if is_backend_available(b)]


def resolve_device(
    device: str | torch.device | None = None,
    *,
    prefer: Sequence[str] = DEFAULT_BACKEND_PRIORITY,
    allow_fallback: bool = False,
) -> torch.device:
    """Resolve a generic compute device ('auto', 'mps', 'cuda', 'cuda:0', 'xpu', 'cpu').

    Args:
        device: Explicit device string/torch.device, `"auto"`, or None (reads
            `MEMORY_GYM_DEVICE` env var, defaulting to `"auto"`).
        prefer: Priority order when `device == "auto"`. Defaults to
            `("cuda", "mps", "xpu", "cpu")`.
        allow_fallback: If True and an explicitly requested accelerator is
            unavailable, fall back to the best available backend instead of raising.

    Returns:
        Resolved `torch.device`.
    """
    if device is None:
        raw = os.environ.get(DEVICE_ENV_VAR, "auto").strip()
    elif isinstance(device, torch.device):
        if is_backend_available(device):
            return device
        if allow_fallback:
            return resolve_device("auto", prefer=prefer)
        raise RuntimeError(
            f"Requested device '{device}' is not available on this host. "
            f"Available backends: {available_backends(prefer)}."
        )
    else:
        raw = str(device).strip()

    if not raw or raw.lower() == "auto":
        for backend in prefer:
            if is_backend_available(backend):
                return torch.device(backend)
        return torch.device("cpu")

    try:
        parsed = torch.device(raw)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Invalid device specification {device!r}. "
            f"Use 'auto', 'cpu', 'mps', 'cuda', 'cuda:<idx>', or 'xpu'."
        ) from exc

    if is_backend_available(parsed):
        return parsed

    if allow_fallback:
        return resolve_device("auto", prefer=prefer)

    hint = ""
    if parsed.type == "mps" and _mps_built():
        hint = " (PyTorch has MPS built, but Metal GPU access is unavailable in this process.)"
    raise RuntimeError(
        f"Requested device '{parsed}' is not available.{hint} "
        f"Available backends: {available_backends(prefer)}."
    )


def supports_float64(device: torch.device | str) -> bool:
    """Return True if the device supports native FP64 (torch.float64) tensors.

    Apple Silicon MPS does not support float64; CPU and CUDA do.
    """
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "mps":
        return False
    if dev.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and hasattr(xpu, "get_device_capability"):
            try:
                cap = xpu.get_device_capability(dev)
                return bool(cap.get("has_fp64", False))
            except Exception:
                return False
        return False
    return True


def default_dtype(device: torch.device | str, prefer_float64: bool = False) -> torch.dtype:
    """Return float64 when requested and supported by `device`, else float32."""
    if prefer_float64 and supports_float64(device):
        return torch.float64
    return torch.float32


def synchronize(device: torch.device | str) -> None:
    """Synchronize asynchronous accelerator queues so wall-clock timings are exact."""
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and _mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
    elif dev.type == "xpu" and _xpu_available():
        if hasattr(torch.xpu, "synchronize"):
            torch.xpu.synchronize(dev)


def empty_cache(device: torch.device | str) -> None:
    """Release cached allocator memory on accelerator backends (no-op on CPU)."""
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev.type == "mps" and _mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    elif dev.type == "xpu" and _xpu_available():
        if hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()


def seed_everything(seed: int, device: torch.device | str = "cpu") -> None:
    """Seed PyTorch RNGs consistently across CPU and active accelerator backends."""
    dev = torch.device(device) if isinstance(device, str) else device
    torch.manual_seed(int(seed))
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    elif dev.type == "mps" and _mps_available():
        if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(int(seed))
    elif dev.type == "xpu" and _xpu_available():
        if hasattr(torch.xpu, "manual_seed_all"):
            torch.xpu.manual_seed_all(int(seed))


def _accelerator_name(dev: torch.device) -> str:
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return str(torch.cuda.get_device_name(idx))
    if dev.type == "mps":
        machine = platform.machine() or "arm64"
        return f"Apple Silicon MPS ({machine})"
    if dev.type == "xpu" and _xpu_available():
        if hasattr(torch.xpu, "get_device_name"):
            idx = dev.index if dev.index is not None else 0
            return str(torch.xpu.get_device_name(idx))
        return "Intel XPU"
    proc = platform.processor() or platform.machine() or "CPU"
    return f"CPU ({proc})"


def get_device_info(device: torch.device | str | None = None) -> Dict[str, Any]:
    """Return structured metadata describing the active device and host capabilities."""
    dev = resolve_device(device, allow_fallback=True) if not isinstance(device, torch.device) else device
    return {
        "device": str(dev),
        "backend": dev.type,
        "accelerator_name": _accelerator_name(dev),
        "available_backends": available_backends(),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_built": _mps_built(),
        "mps_available": _mps_available(),
        "xpu_available": _xpu_available(),
        "supports_float64": supports_float64(dev),
    }
