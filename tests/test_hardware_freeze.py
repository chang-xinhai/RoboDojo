"""Day-0 Hardware Freeze Gate pytest wrapper."""

from __future__ import annotations

from pathlib import Path

from roboexact.core.gpu_guard import select_healthy_cuda_device
from roboexact.robot.hardware_audit import run_day0_hardware_audit


def test_day0_hardware_freeze_gate():
    dev = select_healthy_cuda_device()
    receipt = run_day0_hardware_audit(
        stencil_path=Path("assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz"),
        adapter_step_path=Path("assets/robots/Panda-Adapter-GS-Mini.stp"),
        device=dev,
    )
    assert receipt.g_min_mm <= 10.0
    assert receipt.g_max_mm >= 80.0
    assert receipt.w_outer_at_36mm_gap_mm == 96.0
    assert receipt.c1_margin_ok, f"C1 low-force margin failed: {receipt}"
    assert receipt.p8_two_peaks_resolved, f"P8 4.25mm PSF failed to resolve 6mm twin pins: {receipt}"
    assert receipt.passed
