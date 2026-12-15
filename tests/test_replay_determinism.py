"""Mandatory 6-DoF Replay Determinism Gate (<= 0.05 mm, <= 0.05 deg, <= 1e-3 N, <= 1e-4 N*m)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roboexact.core.contracts import ActionPacket
from roboexact.core.gpu_guard import select_healthy_cuda_device
from roboexact.env.base_env import RoboExactEnv, RoboExactEnvConfig
from roboexact.env.physics_verifier import verify_6dof_replay_determinism
from roboexact.env.task_registry import make_task
from roboexact.robot.fr3_duo_builder import DEFAULT_HOME_Q_LEFT, DEFAULT_HOME_Q_RIGHT


def test_g7_6dof_replay_determinism():
    dev = select_healthy_cuda_device()
    stencil = str(Path("assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz"))

    def _factory():
        task = make_task("g7_maxwell_mount", difficulty="L2")
        cfg = RoboExactEnvConfig(stencil_path=stencil, render_cameras=False, device=dev)
        return RoboExactEnv(task=task, cfg=cfg)

    actions = []
    for k in range(18):
        qr = DEFAULT_HOME_Q_RIGHT.copy()
        qr[0] += 0.02 * np.sin(0.25 * k)
        qr[3] -= 0.015 * np.cos(0.2 * k)
        actions.append(
            ActionPacket(
                q_target_left=DEFAULT_HOME_Q_LEFT.astype(np.float32),
                q_target_right=qr.astype(np.float32),
                gripper_width_left_m=0.068,
                gripper_width_right_m=0.068 - 0.001 * k,
            )
        )

    rep = verify_6dof_replay_determinism(_factory, seed=42, actions=actions)
    assert rep.passed, f"6-DoF replay determinism failed: {rep}"

    # Verify CUDA-Graph-ON vs CUDA-Graph-OFF parity on the identical seed & action sequence
    env_cg = RoboExactEnv(
        task=make_task("g7_maxwell_mount", difficulty="L2"),
        cfg=RoboExactEnvConfig(stencil_path=stencil, render_cameras=False, use_cuda_graph=True, device=dev),
    )
    env_eager = RoboExactEnv(
        task=make_task("g7_maxwell_mount", difficulty="L2"),
        cfg=RoboExactEnvConfig(stencil_path=stencil, render_cameras=False, use_cuda_graph=False, device=dev),
    )
    env_cg.reset(seed=42)
    env_eager.reset(seed=42)
    for act in actions[:8]:
        obs_c, _ = env_cg.step(act)
        obs_e, _ = env_eager.step(act)
        p_c = env_cg.get_tracked_body_poses()
        p_e = env_eager.get_tracked_body_poses()
        assert float(np.linalg.norm(p_c[:, :3] - p_e[:, :3]).max() * 1e3) <= 0.05, "CUDA Graph vs eager pose drift"
        assert float(np.linalg.norm(obs_c.tactile.oracle_force_w_25hz - obs_e.tactile.oracle_force_w_25hz)) <= 1e-3
        assert float(np.max(np.abs(obs_c.tactile.tactile_depth_fov - obs_e.tactile.tactile_depth_fov))) <= 1e-5
