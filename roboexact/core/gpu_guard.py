"""Healthy GPU discovery and fault-tolerant CUDA device guard (auto-skips faulty GPUs)."""

from __future__ import annotations

import os
from typing import Iterable, Tuple


def _parse_excluded_gpus_env() -> Tuple[int, ...]:
    raw = os.environ.get("ROBOEXACT_EXCLUDED_GPUS", "").strip()
    if not raw:
        return ()
    return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip().isdigit())


DEFAULT_EXCLUDED_GPUS: Tuple[int, ...] = _parse_excluded_gpus_env()


def probe_cuda_device(index: int) -> Tuple[bool, float, str]:
    """Return (is_healthy, free_gib, reason) by running a real CUDA allocation + sync."""
    import torch

    try:
        free_b, total_b = torch.cuda.mem_get_info(index)
        x = torch.ones((64, 64), device=f"cuda:{index}", dtype=torch.float32)
        val = float((x @ x).sum().item())
        if not (val > 0.0):
            return False, 0.0, "non-positive matmul check"
        return True, free_b / (1024.0**3), f"ok ({free_b / 1024**3:.1f}/{total_b / 1024**3:.1f} GiB free)"
    except Exception as exc:  # pragma: no cover - hardware failure path
        return False, 0.0, f"{type(exc).__name__}: {exc}"


def select_healthy_cuda_device(
    preferred: int | None = None,
    excluded: Iterable[int] | None = None,
    min_free_gib: float = 4.0,
) -> str:
    """Return a verified healthy `cuda:<idx>` device string.

    If `CUDA_VISIBLE_DEVICES` is already set to a single healthy GPU, validates and returns `cuda:0`.
    Otherwise probes all non-excluded GPUs and picks the one with highest free VRAM.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this host.")

    # When CUDA_VISIBLE_DEVICES restricts visibility, indices are remapped starting at 0.
    vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    n_dev = torch.cuda.device_count()
    if vis_env:
        visible_phys = [int(tok.strip()) for tok in vis_env.split(",") if tok.strip().isdigit()]
    else:
        visible_phys = list(range(n_dev))

    excluded_set = set(int(i) for i in (_parse_excluded_gpus_env() if excluded is None else excluded))
    candidates: list[Tuple[int, int]] = []  # (logical_idx, physical_idx)
    for logical_idx in range(n_dev):
        phys_idx = visible_phys[logical_idx] if logical_idx < len(visible_phys) else logical_idx
        if phys_idx in excluded_set:
            continue
        candidates.append((logical_idx, phys_idx))

    if preferred is not None:
        for logical_idx, phys_idx in candidates:
            if logical_idx == preferred or phys_idx == preferred:
                ok, free_gib, _ = probe_cuda_device(logical_idx)
                if ok and free_gib >= min_free_gib:
                    return f"cuda:{logical_idx}"

    best_logical: int | None = None
    best_free = -1.0
    diagnostics: list[str] = []
    for logical_idx, phys_idx in candidates:
        ok, free_gib, msg = probe_cuda_device(logical_idx)
        diagnostics.append(f"logical={logical_idx}(phys={phys_idx}): {msg}")
        if ok and free_gib >= min_free_gib and free_gib > best_free:
            best_free = free_gib
            best_logical = logical_idx

    if best_logical is None:
        raise RuntimeError(
            "No healthy CUDA GPU meeting min_free_gib="
            f"{min_free_gib:.1f} GiB found. Diagnostics: {'; '.join(diagnostics)}"
        )
    return f"cuda:{best_logical}"
