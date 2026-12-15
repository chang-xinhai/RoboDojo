"""Mandatory Rigid MJWarp-FlashTac Physics Conservation & Clean Release Gate."""

from __future__ import annotations

from pathlib import Path

from roboexact.core.gpu_guard import select_healthy_cuda_device
from roboexact.env.physics_verifier import verify_rigid_flashtac_conservation


def test_rigid_flashtac_conservation_and_clean_release():
    stencil = Path("assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz")
    dev = select_healthy_cuda_device()
    rep = verify_rigid_flashtac_conservation(stencil_path=stencil, device=dev)
    assert rep.force_conservation_ok, f"Reaction force mismatch: {rep}"
    assert rep.clean_release_ok, f"Non-zero release residual: {rep}"
    assert rep.dt_convergence_ok, f"Timestep convergence failed: {rep}"
    assert rep.passed
