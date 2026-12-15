"""Right-arm G7 demonstration expert.

Inputs are strictly the 25 Hz `ObservationPacket` (using Track 3a 25 Hz tactile mechanics for
demonstration generation, plus Track 1 optical depth contact gating) and visible staging geometry
(`VisibleStateProxy` only — zero env/model/state handles or hidden latent parameters).
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from ...core.contracts import ActionPacket, ObservationPacket, VisibleStateProxy
from ...planner.curobo_v2_planner import CuRoboV2ArmPlanner
from ...robot.fr3_duo_builder import DEFAULT_HOME_Q_LEFT
from ...robot.kinematics import make_fr3_duo_kinematics, quat_xyzw_to_matrix, rpy_to_matrix
from .assets import DISC_HALF_HEIGHT, PIN_Z, SEATED_DISC_Z

_OPEN = 0.068
# Preserve the radial +X, oppose jaw Y and point hand Z into the work surface.
_HAND = np.diag([1.0, -1.0, -1.0])
_UP = np.array([0.0, 0.0, 1.0])


def _smooth(u):
    return u**3 * (10 - 15 * u + 6 * u**2)


class G7MaxwellExpertController:
    """Plan once per transit, then regulate pad force and moments on every seating tick."""

    def __init__(
        self,
        planner: CuRoboV2ArmPlanner | None = None,
        use_curobo: bool = True,
    ) -> None:
        if planner is None and use_curobo:
            planner = CuRoboV2ArmPlanner(side="right")
        self.planner = planner if use_curobo else None
        self.kin = make_fr3_duo_kinematics()["right"]
        self.reset()

    def reset(self) -> None:
        self._enter("APPROACH_PICK")
        self._q = None
        self._gap = _OPEN
        self._grip_ticks = 0
        self._loaded_ticks = 0
        self._approach_m = 0.003
        self._tilt = np.zeros(2)
        self._moment = np.zeros(2)

    def _enter(self, phase):
        self.phase = phase
        self._ticks = 0
        self._path = None

    def _prepare(self, proxy):
        mount = proxy.visible_objects["mount"]
        board = proxy.visible_objects["breadboard"]
        _, half_width, half_height = mount["stem_half_m"]
        # 1.50 mm nominal indentation per 4.25 mm pad. Actual indentation
        # depends on finger compliance, so gate the lift on both measured pads.
        self.target_grip_width_m = 2 * (half_width - 0.0015)
        self._stem_z = DISC_HALF_HEIGHT + half_height
        self._pick = np.array(mount["staging_xyz_m"]) + self._stem_z * _UP
        self._pick_hand = rpy_to_matrix(0, 0, np.deg2rad(mount["staging_yaw_deg"])) @ _HAND
        self._normal = quat_xyzw_to_matrix(board["quat_xyzw"])[:, 2]
        index = np.array(board["index_direction_w"])
        self._board = np.column_stack((index, np.cross(self._normal, index), self._normal))
        self._seat_hand = self._board @ _HAND
        self._seat = np.array(board["surface_xyz_m"]) + (SEATED_DISC_Z + self._stem_z) * self._normal
        self._above = self._seat + 0.125 * self._normal
        box = {
            "name": "breadboard",
            "center_w": board["box_center_w"],
            "size_xyz": board["box_size_xyz_m"],
            "rot_w": self._board,
        }
        top = box["center_w"][2] + np.abs(self._board[2]) @ np.array(box["size_xyz"]) / 2
        self._lift = self._pick.copy()
        self._lift[2] = max(top + 0.090, self._above[2])
        if self.planner is not None:
            self.planner.update_obstacles([box])

    def _ik(self, p, rotation, seed):
        q, ok, dp, dr = self.kin.solve_ik(
            p,
            rotation,
            seed,
            max_iters=100,
            pos_tol=1e-5,
            rot_tol=5e-5,
            damping=0.018,
            nullspace_gain=0.0,
        )
        if not ok or dp >= 0.0005 or dr >= 0.001:
            raise RuntimeError(f"G7 {self.phase} IK failed ({dp * 1000:.3f} mm, {dr:.5f} rad)")
        return q

    def _ik_path(self, q, p, rotation, steps):
        """Explicit no-cuRobo mode for the canary. Keep the carried part above the fixture."""
        progress = _smooth(np.linspace(0, 1, steps + 1)[1:])
        if self.phase == "APPROACH_PICK":
            end = self._ik(p, rotation, q)
            return q + progress[:, None] * (end - q)
        start = self.kin.fk_all_frames(q)[0]
        delta = Rotation.from_matrix(rotation @ start[:3, :3].T).as_rotvec()
        path = []
        for u in progress:
            orientation = Rotation.from_rotvec(u * delta).as_matrix() @ start[:3, :3]
            q = self._ik(start[:3, 3] + u * (p - start[:3, 3]), orientation, q)
            path.append(q)
        return path

    def _move(self, obs, pos, rot, steps, next_phase, *, free=False):
        if self._path is None:
            q = np.asarray(obs.q_right, dtype=float)
            if self.planner is None:
                path = self._ik_path(q, pos, rot, steps)
            else:
                if free:
                    result = self.planner.plan_to_tcp_pose(q, pos, rot, min_steps=steps)
                else:
                    result = self.planner.plan_cartesian_linear(q, pos, rot, num_steps=steps)
                if not result.success or not len(result.trajectory_q):
                    raise RuntimeError(f"G7 {self.phase} planning failed")
                if free and result.planner_backend == "analytical_ik_fallback":
                    raise RuntimeError(f"G7 {self.phase} has no collision-checked cuRobo path")
                path = list(result.trajectory_q)
                path[-1] = self._ik(pos, rot, path[-1])
            self._path = deque(path)
        if self._path:
            self._q = self._path.popleft()
            return

        # Do not close the fingers or start a new trajectory while the joints lag.
        tcp = obs.ee_pose_right_w
        dp = np.linalg.norm(tcp[:3] - pos)
        dr = np.linalg.norm(quat_xyzw_to_matrix(tcp[3:]) - rot)
        if dp < (0.00025 if self.phase == "DESCEND_PICK" else 0.0008) and dr < 0.004:
            self._enter(next_phase)

    def _pinch(self, obs, forces, slip):
        """Bilateral optical contact plus normal load. Pause transport on incipient slip."""
        jaw = quat_xyzw_to_matrix(obs.ee_pose_right_w[3:])[:, 1]
        loads = (forces @ jaw) * np.array([1, -1])
        depth = np.max(obs.tactile.tactile_depth_fov[2:4], axis=(1, 2))
        nominal = self.target_grip_width_m
        if self.phase == "GRASP" and self._ticks <= 10:
            self._gap = _OPEN + (nominal - _OPEN) * _smooth(self._ticks / 10)
            return False
        if loads.max() > 12.0 or depth.max() > 0.00175:
            self._gap += 0.0001
        elif loads.min() < 6.0 or slip > 0.15:
            self._gap -= 0.0001
        self._gap = float(np.clip(self._gap, nominal - 0.0005, nominal + 0.0005))
        return bool(loads.min() >= 5.0 and depth.min() > 0.00005 and slip < 0.25)

    def _seat_tick(self, obs, forces, preload):
        # Before contact the net pad force points down under the payload's weight.
        # Advance slowly, then use finite normal admittance about 3 N.
        if preload < 0.2:
            advance = 0.00025 if self._approach_m > 0.0005 else 0.00010
        else:
            advance = np.clip((3.0 - preload) * 0.000055, -0.00020, 0.00010)
            # Shift both pad moments to the TCP before resolving roll and pitch (consistent Track 3a wrench).
            jaw = quat_xyzw_to_matrix(obs.ee_pose_right_w[3:])[:, 1]
            arm = 0.5 * obs.gripper_width_right_m * jaw
            torque = obs.tactile.oracle_torque_w_25hz[2:4].sum(axis=0) + np.cross(arm, forces[0] - forces[1])
            self._moment = 0.6 * self._moment + 0.4 * (self._board.T @ torque)[:2]
            # Follow the reaction moment to lift the loaded edge, with a weak
            # return to the indexed plane. Pivot about the pin circle, not the wrist.
            self._tilt = np.clip(0.85 * self._tilt + 0.035 * self._moment, -0.004, 0.004)
        self._approach_m = float(np.clip(self._approach_m - advance, -0.0020, 0.003))
        leveled = self._board @ rpy_to_matrix(*self._tilt, 0.0)
        pos = self._seat + self._approach_m * self._normal
        pos += (self._stem_z - PIN_Z) * (leveled[:, 2] - self._normal)
        self._q = self._ik(pos, leveled @ _HAND, self._q)
        balanced = 2.0 <= preload <= 5.0 and np.linalg.norm(self._moment) < 0.015
        self._loaded_ticks = self._loaded_ticks + 1 if balanced else 0
        if self._loaded_ticks >= 3:
            self._release_start = self._gap
            self._enter("RELEASE")

    def step(self, obs: ObservationPacket, visible_state_proxy: VisibleStateProxy) -> ActionPacket:
        if self._q is None:
            self._prepare(visible_state_proxy)
            self._q = obs.q_right.copy()

        phase = self.phase
        self._ticks += 1
        forces = np.asarray(obs.tactile.oracle_force_w_25hz[2:4], dtype=float)
        slip = float(np.max(obs.tactile.oracle_slip_ratio_25hz[2:4]))
        preload = float(forces.sum(axis=0) @ self._normal)
        if phase == "APPROACH_PICK":
            self._move(obs, self._pick + 0.075 * _UP, self._pick_hand, 48, "DESCEND_PICK", free=True)
        elif phase == "DESCEND_PICK":
            self._move(obs, self._pick, self._pick_hand, 16, "GRASP")
        elif phase == "GRASP":
            secure = self._pinch(obs, forces, slip)
            self._grip_ticks = self._grip_ticks + 1 if secure else 0
            if self._grip_ticks >= 3:
                self._enter("LIFT")
        elif phase in ("LIFT", "TRANSPORT_ABOVE_BREADBOARD", "SEAT_APPROACH"):
            if self._pinch(obs, forces, slip):
                if phase == "LIFT":
                    self._move(obs, self._lift, self._pick_hand, 31, "TRANSPORT_ABOVE_BREADBOARD", free=True)
                elif phase == "TRANSPORT_ABOVE_BREADBOARD":
                    self._move(obs, self._above, self._seat_hand, 56, "SEAT_APPROACH", free=True)
                else:
                    self._move(obs, self._seat + 0.003 * self._normal, self._seat_hand, 25, "PRELOAD")
        elif phase == "PRELOAD":
            if self._pinch(obs, forces, slip) or preload > 5.0:
                self._seat_tick(obs, forces, preload)
            else:
                self._loaded_ticks = 0
        elif phase == "RELEASE":
            self._gap = self._release_start + (_OPEN - self._release_start) * _smooth(min(1, self._ticks / 8))
            if obs.gripper_width_right_m >= 0.054:
                self._retract = obs.ee_pose_right_w[:3] + 0.055 * self._normal
                self._enter("RETRACT")
        elif phase == "RETRACT":
            self._gap = _OPEN
            self._move(obs, self._retract, self._seat_hand, 6, "HOLD")
        # HOLD continues commanding the last retracted pose with both hands open.
        return ActionPacket(
            q_target_left=DEFAULT_HOME_Q_LEFT.astype(np.float32),
            q_target_right=self._q.astype(np.float32),
            gripper_width_left_m=_OPEN,
            gripper_width_right_m=self._gap,
            metadata={"phase": phase, "preload_n": preload, "slip_ratio": slip},
        )
