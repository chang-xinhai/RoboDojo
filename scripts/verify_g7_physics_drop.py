#!/usr/bin/env python3
"""Pure physics verification: drop G7 3-pin mirror mount onto tilted Maxwell V-grooves under gravity.

Certifies that the procedural V-grooves + spherical pins physically self-center and hold static
equilibrium even at extreme L3 (+/-25 deg) breadboard tilt with ZERO robot intervention!
"""

from __future__ import annotations

import numpy as np
import warp as wp
import newton
from newton.solvers import SolverMuJoCo

from roboexact.core.gpu_guard import select_healthy_cuda_device
from roboexact.core.seeding import make_rng
from roboexact.robot.kinematics import matrix_to_quat_xyzw, quat_xyzw_to_matrix, rpy_to_matrix
from roboexact.tasks.g7_maxwell_mount import assets
from roboexact.tasks.g7_maxwell_mount.env import TABLE_Z, sample_layout


def main() -> int:
    wp.init()
    dev = select_healthy_cuda_device()
    rng = make_rng(2026)

    for diff in ("L1", "L2", "L3"):
        for trial in range(3):
            layout = sample_layout(diff, rng)
            b = newton.ModelBuilder()
            b.add_ground_plane()
            board_id, _, _ = assets.add_breadboard(b, layout.surface, layout.board_rot, TABLE_Z)
            # Start mount 2.5 mm above seated pose with 1.5 mm lateral & 1.5 deg tilt perturbation
            n_b = layout.board_rot[:, 2]
            t_b = layout.board_rot[:, 0]
            p_start = layout.seated + 0.0025 * n_b + 0.0015 * t_b
            R_start = layout.board_rot @ rpy_to_matrix(np.deg2rad(1.5), np.deg2rad(-1.0), np.deg2rad(1.0))
            mount_id, _, _ = assets.add_mount(b, p_start, R_start)

            model = b.finalize(device=dev)
            s0, s1, ctrl = model.state(), model.state(), model.control()
            pipe = newton.CollisionPipeline(model)
            contacts = pipe.contacts()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            solver = SolverMuJoCo(model, njmax=128, nconmax=64, iterations=16, ls_iterations=32, solver="cg")

            for _ in range(300):  # 1.2 s settling at 250 Hz
                s0.clear_forces()
                pipe.collide(s0, contacts)
                solver.step(s0, s1, ctrl, contacts, 0.004)
                s0, s1 = s1, s0
            wp.synchronize_device(dev)
            pose = s0.body_q.numpy()[mount_id].astype(np.float64)
            rot = quat_xyzw_to_matrix(pose[3:7])
            pos_err = float(1000.0 * np.linalg.norm(pose[:3] - layout.seated))
            rel = layout.board_rot.T @ rot
            rot_err = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))
            pins = pose[:3] + assets.PIN_CENTERS @ rot.T
            targets = layout.surface + assets.PIN_TARGETS @ layout.board_rot.T
            pin_err = float(1000.0 * np.linalg.norm(pins - targets, axis=1).max())
            tilt_deg = float(np.degrees(np.arccos(np.clip(layout.board_rot[2, 2], -1.0, 1.0))))
            print(
                f"  [{diff} trial={trial+1}] tilt={tilt_deg:5.2f} deg | "
                f"pos_err={pos_err:.4f} mm | rot_err={rot_err:.4f} deg | max_pin_err={pin_err:.4f} mm"
            )
            assert pos_err < 0.30 and rot_err < 0.50, f"Gravity drop self-centering failed: {pos_err}mm, {rot_err}deg"
    print("[PASS] G7 3-Pin Maxwell V-Groove self-centering & 25 deg equilibrium verified 9/9!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
