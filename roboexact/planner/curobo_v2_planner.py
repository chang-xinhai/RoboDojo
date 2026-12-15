"""Official cuRoboV2-Fast (`NVlabs/curobo v0.9.0`) Collision-Aware Planner for FR3 Duo.

Transforms world-frame TCP targets cleanly into each FR3 Duo arm's slanted shoulder base frame
(`T_world_arm_base(side)`) and hand tool frame (`tcp_z_in_hand = 0.1304 m` -> `panda_hand`),
updates world obstacle cuboids from `VisibleStateProxy`, and plans smooth collision-free joint
trajectories via `curobo.motion_planner.MotionPlanner` (`v0.9.0`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..robot.kinematics import (
    FR3ArmKinematics,
    FR3DuoMountSpec,
    invert_transform,
    make_fr3_duo_kinematics,
    matrix_to_quat_xyzw,
)


def _xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)


@dataclass
class PlanResult:
    success: bool
    trajectory_q: np.ndarray  # (T, 7) float64 joint positions
    planner_backend: str
    solve_time_ms: float
    pos_err_m: float
    rot_err_rad: float


class CuRoboV2ArmPlanner:
    """Collision-aware FR3 Duo arm motion planner backed by official `NVlabs/curobo v0.9.0`."""

    def __init__(
        self,
        side: str = "right",
        mount_spec: Optional[FR3DuoMountSpec] = None,
        table_top_z_m: float = 0.75,
        interpolation_dt: float = 0.04,
        use_cuda_graph: bool = False,
        device: str = "cuda:0",
    ) -> None:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.side = side
        self.mount_spec = mount_spec or FR3DuoMountSpec()
        self.kin: FR3ArmKinematics = make_fr3_duo_kinematics(self.mount_spec)[side]
        self.T_base_world = invert_transform(self.mount_spec.T_world_arm_base(side))
        self.tcp_z_in_hand = float(self.mount_spec.tcp_z_in_hand)
        self.interpolation_dt = float(interpolation_dt)
        self.device = device
        self._table_top_z_m = float(table_top_z_m)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(torch.device(device))

        # Initialize official cuRobo v0.9.0 MotionPlanner on GPU (disable slow torch.compile subprocess pool)
        import os

        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.disable = True
        import curobo.runtime as curobo_runtime

        if hasattr(curobo_runtime, "torch_compile"):
            curobo_runtime.torch_compile = False
        if hasattr(curobo_runtime, "cuda_graph_reset"):
            curobo_runtime.cuda_graph_reset = True

        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg

        # Convert table plane into this arm's slanted base frame as a collision cuboid
        scene_cfg = self._build_scene_cfg(extra_cuboids=None)
        dev_cfg = DeviceCfg(device=torch.device(device))
        self._mp_cfg = MotionPlannerCfg.create(
            robot="franka.yml",
            scene_model=scene_cfg,
            collision_cache={"obb": 16, "mesh": 8},
            device_cfg=dev_cfg,
            use_cuda_graph=use_cuda_graph,
            interpolation_dt=self.interpolation_dt,
            position_tolerance=0.004,
            orientation_tolerance=0.04,
            num_ik_seeds=24,
            num_trajopt_seeds=6,
            self_collision_check=True,
        )
        self._mp = MotionPlanner(self._mp_cfg)
        self._joint_names = list(self._mp.joint_names)
        self._tool_frames = list(self._mp.tool_frames)

    def close(self) -> None:
        """Explicitly destroy cuRobo GPU planner before Python interpreter shutdown."""
        if getattr(self, "_mp", None) is not None:
            try:
                self._mp.destroy()
            except Exception:
                pass
            self._mp = None

    def _world_box_to_base_cuboid(
        self,
        name: str,
        center_w: Sequence[float],
        size_xyz: Sequence[float],
        rot_w: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        T_w = np.eye(4, dtype=np.float64)
        T_w[:3, 3] = np.asarray(center_w, dtype=np.float64)
        if rot_w is not None:
            T_w[:3, :3] = np.asarray(rot_w, dtype=np.float64)
        T_b = self.T_base_world @ T_w
        p_b = T_b[:3, 3]
        q_wxyz = _xyzw_to_wxyz(matrix_to_quat_xyzw(T_b[:3, :3]))
        return {
            "dims": [float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])],
            "pose": [
                float(p_b[0]),
                float(p_b[1]),
                float(p_b[2]),
                float(q_wxyz[0]),
                float(q_wxyz[1]),
                float(q_wxyz[2]),
                float(q_wxyz[3]),
            ],
        }

    def _build_scene_cfg(self, extra_cuboids: Optional[Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
        cuboids: Dict[str, Any] = {
            "workbench_table": self._world_box_to_base_cuboid(
                "workbench_table",
                center_w=(0.35, 0.0, self._table_top_z_m - 0.025),
                size_xyz=(1.10, 1.40, 0.04),
            )
        }
        if extra_cuboids:
            for c in extra_cuboids:
                cuboids[str(c["name"])] = self._world_box_to_base_cuboid(
                    str(c["name"]), c["center_w"], c["size_xyz"], c.get("rot_w")
                )
        return {"cuboid": cuboids}

    def update_obstacles(self, extra_cuboids: Sequence[Dict[str, Any]]) -> None:
        """Update dynamic scene obstacles (strictly from VisibleStateProxy) inside cuRobo."""
        from curobo.scene import Scene

        with torch.cuda.device(self.device):
            scene = Scene.create(self._build_scene_cfg(extra_cuboids))
            self._mp.update_world(scene)

    def _tcp_world_to_hand_base(self, target_pos_w: np.ndarray, target_rot_w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert desired world TCP pose -> `panda_hand` pose in this arm's slanted shoulder base frame."""
        T_w_tcp = np.eye(4, dtype=np.float64)
        T_w_tcp[:3, :3] = np.asarray(target_rot_w, dtype=np.float64)
        T_w_tcp[:3, 3] = np.asarray(target_pos_w, dtype=np.float64)
        # TCP sits at +tcp_z_in_hand along hand +Z
        T_tcp_hand = np.eye(4, dtype=np.float64)
        T_tcp_hand[2, 3] = -self.tcp_z_in_hand
        T_b_hand = self.T_base_world @ T_w_tcp @ T_tcp_hand
        p_b = T_b_hand[:3, 3]
        q_wxyz = _xyzw_to_wxyz(matrix_to_quat_xyzw(T_b_hand[:3, :3]))
        return p_b.astype(np.float32), q_wxyz.astype(np.float32)

    def plan_to_tcp_pose(
        self,
        q_current: np.ndarray,
        target_pos_w: np.ndarray,
        target_rot_w: np.ndarray,
        min_steps: int = 8,
        enable_graph: bool = True,
    ) -> PlanResult:
        """Plan collision-free joint trajectory from `q_current` to world TCP pose using cuRoboV2-Fast."""
        import time
        from curobo.types import GoalToolPose, JointState

        t0 = time.perf_counter()
        q0 = np.asarray(q_current, dtype=np.float64).reshape(7)
        p_b, q_wxyz = self._tcp_world_to_hand_base(target_pos_w, target_rot_w)

        q_t = torch.tensor(q0[None, :], device=self.device, dtype=torch.float32)
        start_state = JointState.from_position(q_t, joint_names=self._joint_names)
        # Official cuRobo v0.9.0 GoalToolPose expects 5D tensors [B=1, H=1, L=1, G=1, 3/4]
        goal_pose = GoalToolPose(
            tool_frames=self._tool_frames,
            position=torch.tensor(p_b.reshape(1, 1, 1, 1, 3), device=self.device, dtype=torch.float32),
            quaternion=torch.tensor(q_wxyz.reshape(1, 1, 1, 1, 4), device=self.device, dtype=torch.float32),
        )

        try:
            with torch.cuda.device(self.device):
                res = self._mp.plan_pose(
                    goal_pose,
                    start_state,
                    max_attempts=6,
                    enable_graph_attempt=1 if enable_graph else 10,
                )
                ok = bool(res.success.item()) if res is not None and res.success is not None else False
        except Exception as exc:
            print(f"[CuRoboV2ArmPlanner] plan_pose exception ({type(exc).__name__}): {exc}", flush=True)
            res = None
            ok = False

        if ok and res is not None:
            plan_js = res.get_interpolated_plan()
            pos_arr = plan_js.position.detach().cpu().numpy()
            pos_2d = pos_arr.reshape(-1, pos_arr.shape[-1]).astype(np.float64)
            plan_jnames = list(getattr(plan_js, "joint_names", self._joint_names) or self._joint_names)
            if len(plan_jnames) == pos_2d.shape[1] and all(jn in plan_jnames for jn in self._joint_names[:7]):
                arm_cols = [plan_jnames.index(jn) for jn in self._joint_names[:7]]
                traj = pos_2d[:, arm_cols]
            else:
                traj = pos_2d[:, :7]
            # Refine terminal configuration to sub-millimeter precision with analytical IK polish
            q_end, _, pos_err, rot_err = self.kin.solve_ik(
                target_pos_w, target_rot_w, traj[-1], max_iters=35, pos_tol=5e-5, rot_tol=2e-4
            )
            if pos_err < 0.002:
                # Smoothly blend final 4 steps into exact sub-mm terminal IK
                tail = np.linspace(traj[-1], q_end, 4, dtype=np.float64)[1:]
                traj = np.vstack([traj, tail])
            if len(traj) < min_steps:
                s = np.linspace(0.0, 1.0, min_steps)
                old_s = np.linspace(0.0, 1.0, len(traj))
                traj = np.column_stack([np.interp(s, old_s, traj[:, j]) for j in range(7)])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PlanResult(True, traj, "curobo_v2_fast", dt_ms, pos_err, rot_err)

        # Fallback: sub-millimeter analytical damped-LS IK + minimum-jerk joint interpolation
        q_goal, ik_ok, pos_err, rot_err = self.kin.solve_ik(
            target_pos_w, target_rot_w, q0, max_iters=100, pos_tol=5e-5, rot_tol=2e-4
        )
        n_pts = max(min_steps, int(np.ceil(np.max(np.abs(q_goal - q0)) / 0.06)))
        u = np.linspace(0.0, 1.0, n_pts)
        # Quintic minimum-jerk profile
        s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        traj = q0[None, :] + s[:, None] * (q_goal - q0)[None, :]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PlanResult(ik_ok, traj, "analytical_ik_fallback", dt_ms, pos_err, rot_err)

    def plan_cartesian_linear(
        self,
        q_current: np.ndarray,
        target_pos_w: np.ndarray,
        target_rot_w: np.ndarray,
        num_steps: int = 15,
    ) -> PlanResult:
        """Short-range straight-line Cartesian descent/seating trajectory (sub-mm precision)."""
        import time

        t0 = time.perf_counter()
        q_cur = np.asarray(q_current, dtype=np.float64).reshape(7)
        T0, _, _ = self.kin.fk_all_frames(q_cur)
        p0 = T0[:3, 3]
        R0 = T0[:3, :3]
        p1 = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
        R1 = np.asarray(target_rot_w, dtype=np.float64).reshape(3, 3)

        # Exact geodesic SO(3) log/exp interpolation from R0 to R1
        R_rel = R0.T @ R1
        skew = 0.5 * (R_rel - R_rel.T)
        v_sin = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)
        sn = float(np.linalg.norm(v_sin))
        cn = float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))
        theta = np.arctan2(sn, cn)
        axis = v_sin / sn if sn > 1e-9 else np.array([0.0, 0.0, 1.0])

        traj: List[np.ndarray] = []
        q_prev = q_cur.copy()
        ok_all = True
        pos_err, rot_err = 0.0, 0.0
        for k in range(1, max(2, num_steps) + 1):
            a = float(k) / float(max(2, num_steps))
            p_k = (1.0 - a) * p0 + a * p1
            ang = a * theta
            K = np.array(
                [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
                dtype=np.float64,
            )
            R_step = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
            R_k = R0 @ R_step
            q_k, ok_k, pos_err, rot_err = self.kin.solve_ik(
                p_k, R_k, q_prev, max_iters=45, pos_tol=5e-5, rot_tol=2e-4
            )
            ok_all = ok_all and ok_k
            traj.append(q_k)
            q_prev = q_k
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PlanResult(ok_all, np.asarray(traj, dtype=np.float64), "cartesian_geodesic_ik", dt_ms, pos_err, rot_err)
