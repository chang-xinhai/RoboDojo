"""End-to-end G7 Canary Task verification: strict VisibleStateProxy isolation + successful seating."""

from __future__ import annotations

import inspect
from pathlib import Path

from roboexact.core.gpu_guard import select_healthy_cuda_device
from roboexact.env.base_env import RoboExactEnv, RoboExactEnvConfig
from roboexact.env.physics_verifier import audit_visible_state_proxy_isolation
from roboexact.env.task_registry import make_task
from roboexact.tasks.g7_maxwell_mount import G7MaxwellExpertController


def test_g7_expert_signature_and_isolation():
    sig = inspect.signature(G7MaxwellExpertController.step)
    params = list(sig.parameters.keys())
    assert params[:3] == ["self", "obs", "visible_state_proxy"], f"Unexpected expert.step signature: {params}"

    dev = select_healthy_cuda_device()
    task = make_task("g7_maxwell_mount", difficulty="L1")
    env = RoboExactEnv(
        task=task,
        cfg=RoboExactEnvConfig(
            stencil_path=str(Path("assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz")),
            render_cameras=False,
            device=dev,
        ),
    )
    obs, proxy = env.reset(seed=7)
    ok, violations = audit_visible_state_proxy_isolation(proxy)
    assert ok, f"VisibleStateProxy leaked non-primitive/privileged fields: {violations}"

    assert env.cfg.enable_housing_collision is True, "Physical housing + D405 collisions must be enabled by default!"
    expert = G7MaxwellExpertController(planner=None, use_curobo=False)
    expert.reset()
    last_status = None
    saw_contact_phase_lock = False
    for _ in range(260):
        act = expert.step(obs, env.get_visible_state_proxy())
        obs, status = env.step(act)
        last_status = status
        f_r0 = float((obs.tactile.oracle_force_w_25hz[2] ** 2).sum() ** 0.5)
        if not saw_contact_phase_lock and f_r0 > 2.0:
            # Guard against 1-tick stale depth/pressure & 2.5x Track 2 modulus drift
            assert float(obs.tactile.tactile_depth_fov[2].max()) > 1e-4, "tactile_depth_fov lagged behind oracle force!"
            assert float(obs.tactile.oracle_pressure_map_25hz[2].max()) > 100.0, "pressure_pa lagged behind oracle force!"
            f_est = float((obs.tactile.est_force_w[2] ** 2).sum() ** 0.5)
            ratio = f_est / max(f_r0, 1e-6)
            assert 0.30 <= ratio <= 1.80, f"Track 2 est_force_w ({f_est:.2f}N) miscalibrated vs Track 3a ({f_r0:.2f}N)"
            saw_contact_phase_lock = True
        if status.done:
            break

    assert saw_contact_phase_lock, "Never observed bilateral tactile grasp contact during G7 episode"
    assert last_status is not None and last_status.success, f"G7 L1 seed=7 failed: {last_status}"
