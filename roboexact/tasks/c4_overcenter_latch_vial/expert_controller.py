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
        enable_cliff_arrest: bool = True,
        enable_left_brace: bool = True,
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
        self.enable_cliff_arrest = bool(enable_cliff_arrest)
        self.enable_left_brace = bool(enable_left_brace)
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
        # Firm high-traction Left pinch (14-28 N) + positive form-closure against the stepped T-flange
        # to hold the unbolted 1.40 kg instrument case rock-solid under a 16 N latch pull!
        self._brace_gap_nom = float(enc["brace_size_xyz_m"][0]) - 0.0048  # 34 - 4.8 = 29.2 mm
        self._tab_gap_nom = float(tab["size_xyz_m"][0]) - 0.0062          # 18 - 6.2 = 11.8 mm (~24 N/pad -> zero slip at 16 N!)
        self._max_travel_m = float(tab["max_travel_m"])

        # Left pinches brace along +X (`+X_hand = +Y`, D405 faces +Y); Right pinches tab along -X (`+X_hand = -Y`, D405 faces -Y)
        self._R_left = hand_rot_from_z_and_y(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        self._R_right = hand_rot_from_z_and_y(np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0]))

        # Obstacles for cuRobo collision-free approach: enclosure + full 6-vial glass rack guard!
        orig = np.asarray(enc["origin_xyz_m"], dtype=np.float64)
        sz = np.asarray(enc["size_xyz_m"], dtype=np.float64)
        v_base = np.asarray(vial["base_xyz_m"], dtype=np.float64)
        vh = float(vial["height_m"])
        if "rack_bounds_xy_m" in vial:
            rx, ry = vial["rack_bounds_xy_m"]
            rack_cx = 0.5 * (float(rx[0]) + float(rx[1]))
            rack_cy = 0.5 * (float(ry[0]) + float(ry[1]))
            rack_sx = (float(rx[1]) - float(rx[0])) + 0.008
            rack_sy = (float(ry[1]) - float(ry[0])) + 0.008
        else:
            vr = float(vial["radius_m"])
            rack_cx, rack_cy = float(v_base[0]), float(v_base[1])
            rack_sx = rack_sy = 2.0 * vr + 0.008
        obs_boxes = [
            {
                "name": "c4_enclosure_box",
                "center_w": (orig + np.array([0.0, 0.0, 0.5 * sz[2]])).tolist(),
                "size_xyz": sz.tolist(),
            },
            {
                "name": "c4_glass_vial_guard",
                "center_w": [rack_cx, rack_cy, float(v_base[2]) + 0.5 * vh],
                "size_xyz": [rack_sx, rack_sy, vh + 0.010],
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
            if self.enable_left_brace:
                if not self._l_arrived:
                    self._l_arrived = self.left.step_to_pose(
                        obs, self._brace_pos + 0.090 * _UP, self._R_left, 36, free=True, label="L_above_brace"
                    )
            else:
                self._l_arrived = True
            if not self._r_arrived:
                self._r_arrived = self.right.step_to_pose(
                    obs, self._tab_pos + 0.090 * _UP, self._R_right, 36, free=True, label="R_above_tab"
                )
            if self._l_arrived and self._r_arrived:
                self._enter("DESCEND_BOTH")

        elif phase == "DESCEND_BOTH":
            if self.enable_left_brace:
                if not self._l_arrived:
                    self._l_arrived = self.left.step_to_pose(
                        obs, self._brace_pos, self._R_left, 18, free=False, pos_arrive_m=0.0008, label="L_descend"
                    )
            else:
                self._l_arrived = True
            if not self._r_arrived:
                self._r_arrived = self.right.step_to_pose(
                    obs, self._tab_pos, self._R_right, 18, free=False, pos_arrive_m=0.0008, label="R_descend"
                )
            if self._l_arrived and self._r_arrived:
                self._enter("GRASP_BOTH")

        elif phase == "GRASP_BOTH":
            if self.enable_left_brace:
                self.left.gap_cmd, l_ok, _, _ = regulate_bilateral_pinch(
                    obs, "left", self.left.gap_cmd, self._brace_gap_nom,
                    close_ticks=self._ticks, ramp_ticks=12, min_load_n=12.0, max_load_n=28.0,
                    max_depth_m=0.0032, gap_margin_m=0.0020,
                )
                self._l_grip_ticks = self._l_grip_ticks + 1 if l_ok else 0
            else:
                self._l_grip_ticks = 3
            self.right.gap_cmd, r_ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._tab_gap_nom,
                close_ticks=self._ticks, ramp_ticks=12, min_load_n=19.0, max_load_n=44.0,
                max_depth_m=0.0038, gap_margin_m=0.0028,
            )
            self._r_grip_ticks = self._r_grip_ticks + 1 if r_ok else 0
            if (self._l_grip_ticks >= 3 and self._r_grip_ticks >= 3) or self._ticks >= 28:
                self._pull_y_cmd = float(obs.ee_pose_right_w[1])
                self._peak_pull_n = 0.0
                self._enter("PULL_OVERCENTER")

        elif phase == "PULL_OVERCENTER":
            if self.enable_left_brace:
                # Actively brace +2.0 mm in +Y against the rigid steel return flange so the unbolted
                # 1.40 kg instrument case stays locked (< 0.8 mm slip) under the 16 N latch pull!
                self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                    obs, "left", self.left.gap_cmd, self._brace_gap_nom,
                    min_load_n=14.0, max_load_n=30.0, max_depth_m=0.0034, gap_margin_m=0.0022,
                )
                p_brace_lock = self._brace_pos + np.array([0.0, 0.0020, 0.0], dtype=np.float64)
                self.left.q_cmd = self.left.solve_ik(
                    p_brace_lock, self._R_left, self.left.q_cmd, nullspace_gain=0.0, label="L_brace_lock"
                )
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._tab_gap_nom,
                min_load_n=20.0, max_load_n=46.0, max_depth_m=0.0038, gap_margin_m=0.0028,
            )

            self._peak_pull_n = max(self._peak_pull_n, pull_tick_max)
            tcp_r = np.asarray(obs.ee_pose_right_w[:3], dtype=np.float64)
            measured_travel = float(self._tab_pos[1] - tcp_r[1])

            if self.enable_cliff_arrest:
                snap_detected = bool(
                    self._peak_pull_n >= 8.5
                    and measured_travel >= 0.0128
                    and pull_now <= 0.35
                )
                safety_stop = measured_travel >= 0.0205
                if snap_detected or safety_stop:
                    y_arrest = max(float(tcp_r[1]) - 0.0015, float(self._tab_pos[1]) - 0.0160)
                    self._arrest_pos = np.array([self._tab_pos[0], y_arrest, self._tab_pos[2]], dtype=np.float64)
                    self.right.q_cmd = self.right.solve_ik(
                        self._arrest_pos, self._R_right, self.right.q_cmd, nullspace_gain=0.0, label="R_arrest"
                    )
                    self._enter("ARREST_HOLD")
                else:
                    step_dy = 0.00075 if pull_now < 8.0 else 0.00055
                    max_lead_y = float(tcp_r[1]) - 0.0055
                    min_y_limit = float(self._tab_pos[1]) - 0.0225
                    self._pull_y_cmd = max(min_y_limit, max(max_lead_y, self._pull_y_cmd - step_dy))
                    p_tgt = np.array([self._tab_pos[0], self._pull_y_cmd, self._tab_pos[2]], dtype=np.float64)
                    self.right.q_cmd = self.right.solve_ik(
                        p_tgt, self._R_right, self.right.q_cmd, nullspace_gain=0.0, label="R_pull"
                    )
            else:
                # Open-loop vision baseline (NO 250 Hz tactile cliff arrest!): pulls steadily across the
                # 38 mm rail stroke — recoiling right through the 8 ms snap cliff into the 6 glass bottles!
                step_dy = 0.0018
                min_y_limit = float(self._tab_pos[1]) - 0.036
                self._pull_y_cmd = max(min_y_limit, self._pull_y_cmd - step_dy)
                p_tgt = np.array([self._tab_pos[0], self._pull_y_cmd, self._tab_pos[2]], dtype=np.float64)
                self.right.q_cmd = self.right.solve_ik(
                    p_tgt, self._R_right, self.right.q_cmd, nullspace_gain=0.0, label="R_openloop_pull"
                )
                if measured_travel >= 0.034 or self._ticks >= 45:
                    self._arrest_pos = p_tgt.copy()
                    self._enter("ARREST_HOLD")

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
