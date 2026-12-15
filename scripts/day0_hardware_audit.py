#!/usr/bin/env python3
"""Day-0 Hardware Freeze Gate CLI: audits FR3 Duo + Franka Hand + Panda-Adapter-GS-Mini + GelSight Mini."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from roboexact.core.gpu_guard import select_healthy_cuda_device
from roboexact.robot.hardware_audit import run_day0_hardware_audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Run RoboExact Day-0 Hardware Freeze Gate Audit.")
    ap.add_argument(
        "--stencil",
        default="assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz",
        help="Path to compiled 4.25 mm GelSight Mini FlashTac stencil.",
    )
    ap.add_argument(
        "--adapter-step",
        default="assets/robots/Panda-Adapter-GS-Mini.stp",
        help="Path to official Panda-Adapter-GS-Mini.stp CAD file.",
    )
    ap.add_argument(
        "--out-json",
        default="outputs/day0_hardware_freeze_receipt.json",
        help="Output JSON receipt path.",
    )
    args = ap.parse_args()

    device = select_healthy_cuda_device()
    receipt = run_day0_hardware_audit(
        stencil_path=Path(args.stencil),
        adapter_step_path=Path(args.adapter_step),
        device=device,
        out_json_path=Path(args.out_json),
    )
    print(json.dumps(asdict(receipt), indent=2))
    if not receipt.passed:
        raise SystemExit("Day-0 Hardware Freeze Gate FAILED!")
    print(f"\n[PASS] Day-0 Hardware Freeze Gate verified on {device} -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
