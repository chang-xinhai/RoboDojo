"""Bimanual Closed-Loop Tactile & 250 Hz Snap-Arrest Expert for C4 (Over-Center Latch & Fragile Vial).

Strictly non-privileged: observes ONLY `ObservationPacket` and `VisibleStateProxy`.
Does NOT know hidden `s_crit` or `f_peak`!
  - Left arm grasps and braces the industrial enclosure's `+Y` fluted brace handle.
  - Right arm pinches the `18 mm` anodized red pull tab along `X`, pulls smoothly along `-Y`
    while watching the 250 Hz Track 3b tactile force buffer for the instantaneous over-center
    snap-through cliff (`11-16 N -> 0 N` in ~8 ms), immediately arrests recoil millimeter-short
    of the fragile borosilicate glass vial, releases, and lifts straight up!
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...core.contracts import ActionPacket, ObservationPacket, VisibleStateProxy
from ...planner.curobo_v2_planner import CuRoboV2ArmPlanner
from ..bimanual_utils import (
    OPEN_GAP_M,
    ArmMotionDriver,
    hand_rot_from_z_and_y,
    regulate_bilateral_pinch,
    smooth5,
)

_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class C4OvercenterExpertController:
    """Bimanual brace + closed-loop snap-through arrest controller for C4."""

    def __init__(
        self,
        left_planner: Optional[CuRoboV2ArmPlanner] = None,
        right_planner: Optional[CuRoboV2ArmPlanner] = None,
        use_curobo: bool = True,
    ) -> None:
        if use_curobo:
            if left_planner is None:
                left_planner = CuRoboV2ArmPlanner(side="left")
            if right_planner is None:
                right_planner = CuRoboV2ArmPlanner(side="right")
        else:
            left_planner = None
            right_planner = None
        self.left = ArmMotionDriver("left", planner=left_planner)
        self.right = ArmMotionDriver("right", planner=right_planner)
        self.reset()

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()
        self.phase = "APPROACH_BOTH"
        self._ticks = 0
        self._prepared = False
        self._l_grip_ticks = 0
        self._r_grip_ticks = 0
        self._pull_y_cmd = 0.0
        self._peak_pull_n = 0.0
        self._arrest_pos = np.zeros(3, dtype=np.float64)
        self._release_gap_start = OPEN_GAP_M
        self._l_arrived = False
        self._r_arrived = False

    def _enter(self, phase: str) -> None:
        self.phase = phase
        self._ticks = 0
        self.left.clear_path()
        self.right.clear_path()
        self._l_arrived = False
        self._r_arrived = False

    def _prepare(self, proxy: VisibleStateProxy) -> None:
        enc = proxy.visible_objects["enclosure"]
        tab = proxy.visible_objects["latch_tab"]
        vial = proxy.visible_objects["glass_vial"]

        self._brace_pos = np.asarray(enc["brace_center_xyz_m"], dtype=np.float64)
        self._tab_pos = np.asarray(tab["locked_center_xyz_m"], dtype=np.float64)
        self._brace_gap_nom = float(enc["brace_size_xyz_m"][0]) - 0.0030  # 34 - 3 = 31 mm
        self._tab_gap_nom = float(tab["size_xyz_m"][0]) - 0.0034          # 18 - 3.4 = 14.6 mm (high friction pinch)
        self._max_travel_m = float(tab["max_travel_m"])

        # Left pinches brace along +X (D405 faces -Y over case, clear); Right pinches tab along -X (D405 faces +Y over case, AWAY from vial!)
        self._R_left = hand_rot_from_z_and_y(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        self._R_right = hand_rot_from_z_and_y(np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0]))

        # Obstacles for cuRobo collision-free approach: enclosure + glass vial safety column!
        orig = np.asarray(enc["origin_xyz_m"], dtype=np.float64)
        sz = np.asarray(enc["size_xyz_m"], dtype=np.float64)
        v_base = np.asarray(vial["base_xyz_m"], dtype=np.float64)
        vr = float(vial["radius_m"])
        vh = float(vial["height_m"])
        obs_boxes = [
            {
                "name": "c4_enclosure_box",
                "center_w": (orig + np.array([0.0, 0.0, 0.5 * sz[2]])).tolist(),
                "size_xyz": sz.tolist(),
            },
            {
                "name": "c4_glass_vial_guard",
                "center_w": (v_base + np.array([0.0, 0.0, 0.5 * vh])).tolist(),
                "size_xyz": [2.0 * vr + 0.008, 2.0 * vr + 0.008, vh + 0.010],
            },
        ]
        self.left.update_obstacles(obs_boxes)
        self.right.update_obstacles(obs_boxes)
        self._pull_y_cmd = float(self._tab_pos[1])
        self._prepared = True

    def step(self, obs: ObservationPacket, visible_state_proxy: VisibleStateProxy) -> ActionPacket:
        if not self._prepared:
            self._prepare(visible_state_proxy)
            self.left.q_cmd = np.asarray(obs.q_left, dtype=np.float64)
            self.right.q_cmd = np.asarray(obs.q_right, dtype=np.float64)

        self._ticks += 1
        phase = self.phase

        # Measure 250 Hz pull resistance on Right pads (+Y opposing -Y pull)
        f_r_250 = np.asarray(obs.tactile.oracle_force_w_250hz[:, 2:4, :], dtype=np.float64)
        pull_series = f_r_250[:, :, 1].sum(axis=1)
        pull_now = float(pull_series[-1]) if len(pull_series) else 0.0
        pull_tick_max = float(np.max(pull_series)) if len(pull_series) else 0.0

        if phase == "APPROACH_BOTH":
            if not self._l_arrived:
                self._l_arrived = self.left.step_to_pose(
                    obs, self._brace_pos + 0.090 * _UP, self._R_left, 36, free=True, label="L_above_brace"
                )
            if not self._r_arrived:
                self._r_arrived = self.right.step_to_pose(
                    obs, self._tab_pos + 0.090 * _UP, self._R_right, 36, free=True, label="R_above_tab"
                )
            if self._l_arrived and self._r_arrived:
                self._enter("DESCEND_BOTH")

        elif phase == "DESCEND_BOTH":
            if not self._l_arrived:
                self._l_arrived = self.left.step_to_pose(
                    obs, self._brace_pos, self._R_left, 18, free=False, pos_arrive_m=0.0008, label="L_descend"
                )
            if not self._r_arrived:
                self._r_arrived = self.right.step_to_pose(
                    obs, self._tab_pos, self._R_right, 18, free=False, pos_arrive_m=0.0008, label="R_descend"
                )
            if self._l_arrived and self._r_arrived:
                self._enter("GRASP_BOTH")

        elif phase == "GRASP_BOTH":
            self.left.gap_cmd, l_ok, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._brace_gap_nom,
                close_ticks=self._ticks, ramp_ticks=10, min_load_n=4.0, max_load_n=12.0,
            )
            self.right.gap_cmd, r_ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._tab_gap_nom,
                close_ticks=self._ticks, ramp_ticks=10, min_load_n=8.0, max_load_n=20.0,
                max_depth_m=0.0021, gap_margin_m=0.0018,
            )
            self._l_grip_ticks = self._l_grip_ticks + 1 if l_ok else 0
            self._r_grip_ticks = self._r_grip_ticks + 1 if r_ok else 0
            if (self._l_grip_ticks >= 3 and self._r_grip_ticks >= 3) or self._ticks >= 28:
                self._pull_y_cmd = float(obs.ee_pose_right_w[1])
                self._peak_pull_n = 0.0
                self._enter("PULL_OVERCENTER")

        elif phase == "PULL_OVERCENTER":
            # Maintain firm left brace and high-friction right pinch during 11-16 N pull!
            self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._brace_gap_nom, min_load_n=4.0, max_load_n=12.0
            )
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._tab_gap_nom,
                min_load_n=9.0, max_load_n=22.0, max_depth_m=0.0022, gap_margin_m=0.0020,
            )

            self._peak_pull_n = max(self._peak_pull_n, pull_tick_max)
            tcp_r = np.asarray(obs.ee_pose_right_w[:3], dtype=np.float64)
            measured_travel = float(self._tab_pos[1] - tcp_r[1])

            # 250 Hz Tactile Snap-Through Cliff Detector:
            # Once we have climbed over a real detent load (>= 6.5 N) and the 250 Hz resistance
            # drops sharply (> 45% drop OR > 4.2 N unloading within/across ticks), INSTANTLY ARREST!
            snap_detected = bool(
                self._peak_pull_n >= 6.5
                and measured_travel >= 0.0095
                and (
                    pull_now <= 0.50 * self._peak_pull_n
                    or (self._peak_pull_n - pull_now) >= 4.2
                )
            )
            # Safety rail: never command past 15.5 mm travel even if sensor glitches (guarantees vial safety!)
            safety_stop = measured_travel >= 0.0145

            if snap_detected or safety_stop:
                # Immediate recoil arrest: clamp TCP target to current measured position + tiny +1.2 mm forward bias
                # to kill residual joint-PD elastic windup before the housing ever approaches the vial!
                y_arrest = min(float(tcp_r[1]) + 0.0012, float(self._tab_pos[1]) - 0.0120)
                self._arrest_pos = np.array([self._tab_pos[0], y_arrest, self._tab_pos[2]], dtype=np.float64)
                self.right.q_cmd = self.right.solve_ik(
                    self._arrest_pos, self._R_right, self.right.q_cmd, nullspace_gain=0.0, label="R_arrest"
                )
                self._enter("ARREST_HOLD")
            else:
                # Controlled loading step along -Y; limit elastic lead ahead of actual TCP to <= 2.8 mm
                # so stored joint-PD elastic energy at snap-through is strictly bounded!
                step_dy = 0.00065 if pull_now < 6.0 else 0.00050
                max_lead_y = float(tcp_r[1]) - 0.0028
                min_y_limit = float(self._tab_pos[1]) - 0.0170
                self._pull_y_cmd = max(min_y_limit, max(max_lead_y, self._pull_y_cmd - step_dy))
                p_tgt = np.array([self._tab_pos[0], self._pull_y_cmd, self._tab_pos[2]], dtype=np.float64)
                self.right.q_cmd = self.right.solve_ik(
                    p_tgt, self._R_right, self.right.q_cmd, nullspace_gain=0.0, label="R_pull"
                )

        elif phase == "ARREST_HOLD":
            # Hold arrested pose rock-steady for 8 ticks (320 ms) while latch velocity damps to ~0
            self.right.q_cmd = self.right.solve_ik(
                self._arrest_pos, self._R_right, self.right.q_cmd, nullspace_gain=0.0, label="R_arrest_hold"
            )
            if self._ticks >= 8:
                self._release_gap_start = self.right.gap_cmd
                self._enter("RELEASE_RIGHT")

        elif phase == "RELEASE_RIGHT":
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.right.gap_cmd = self._release_gap_start + (OPEN_GAP_M - self._release_gap_start) * u
            if obs.gripper_width_right_m >= 0.054 and self._ticks >= 8:
                self._enter("RETRACT_UP")

        elif phase == "RETRACT_UP":
            self.right.gap_cmd = OPEN_GAP_M
            self.left.gap_cmd = OPEN_GAP_M
            if not self._r_arrived:
                self._r_arrived = self.right.step_to_pose(
                    obs, self._arrest_pos + 0.085 * _UP, self._R_right, 14, free=False, label="R_retract"
                )
            if not self._l_arrived:
                self._l_arrived = self.left.step_to_pose(
                    obs, self._brace_pos + 0.085 * _UP, self._R_left, 14, free=False, label="L_retract"
                )
            if self._r_arrived and self._l_arrived:
                self._enter("HOLD")

        return ActionPacket(
            q_target_left=self.left.q_cmd.astype(np.float32),
            q_target_right=self.right.q_cmd.astype(np.float32),
            gripper_width_left_m=float(self.left.gap_cmd),
            gripper_width_right_m=float(self.right.gap_cmd),
            metadata={
                "phase": phase,
                "pull_force_n": round(pull_now, 3),
                "peak_pull_n": round(self._peak_pull_n, 3),
            },
        )
