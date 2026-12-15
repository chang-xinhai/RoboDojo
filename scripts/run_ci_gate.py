#!/usr/bin/env python3
"""Unified RoboExact CI Gate Runner (Tier-1 Fast Gate + Physics Conservation + 6-DoF Replay + Canary)."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


def _run_direct(test_files: list[str]) -> int:
    """Fallback test runner when pytest is not installed in the active Python environment."""
    passed = 0
    failed = 0
    for tf in test_files:
        spec = importlib.util.spec_from_file_location(Path(tf).stem, tf)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(dir(mod)):
            if name.startswith("test_") and callable(getattr(mod, name)):
                fn = getattr(mod, name)
                try:
                    fn()
                    print(f"  PASS  {tf}::{name}", flush=True)
                    passed += 1
                except Exception as exc:
                    print(f"  FAIL  {tf}::{name} -> {type(exc).__name__}: {exc}", flush=True)
                    failed += 1
    print(f"\n[RoboExact CI] Summary: {passed} passed, {failed} failed", flush=True)
    return 0 if failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Run RoboExact CI verification gates.")
    ap.add_argument("--full", action="store_true", help="Include full G7 canary rollout test.")
    args = ap.parse_args()

    tests = [
        "tests/test_camera_specs.py",
        "tests/test_hdf5_schema.py",
        "tests/test_flashtac_conservation.py",
        "tests/test_hardware_freeze.py",
        "tests/test_replay_determinism.py",
        "tests/test_flagship_tasks.py",
    ]
    if args.full:
        tests.append("tests/test_g7_canary.py")

    has_pytest = False
    try:
        import pytest  # noqa: F401

        has_pytest = True
    except Exception:
        has_pytest = False

    if has_pytest:
        cmd = [sys.executable, "-m", "pytest", "-v"] + tests
        print("[RoboExact CI] Running:", " ".join(cmd), flush=True)
        return subprocess.call(cmd)
    print("[RoboExact CI] Running built-in Python CI gate harness...", flush=True)
    return _run_direct(tests)


if __name__ == "__main__":
    raise SystemExit(main())
