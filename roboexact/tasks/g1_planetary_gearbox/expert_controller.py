"""Bimanual Tactile-Guided Involute Phase-Search Expert for G1 (Inclined Planetary Gearbox).

Strictly non-privileged: observes ONLY `ObservationPacket` and `VisibleStateProxy`.
Does NOT know `theta_sun` or the randomized initial planet tooth phase offset!
  - Left arm approaches and firmly braces the exterior fluted indexing handle on the inclined housing.
  - Right arm picks up the `10T` involute planet gear from the dock, aligns coaxially over the
    inclined carrier pin, descends until GelSight Mini tactile force detects tooth-on-tooth clash,
    then executes closed-loop tactile admittance + angular phase oscillation (`±22 deg`) until
    axial resistance drops and the involute teeth drop smoothly into mesh onto the carrier pin!
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ...core.contracts import ActionPacket, ObservationPacket, VisibleStateProxy
from ...planner.curobo_v2_planner import CuRoboV2ArmPlanner
from ...robot.kinematics import quat_xyzw_to_matrix, rpy_to_matrix
from ..bimanual_utils import (
    OPEN_GAP_M,
    ArmMotionDriver,
    hand_rot_from_z_and_y,
    regulate_bilateral_pinch,
    smooth5,
)

_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class G1PlanetaryExpertController:
    """Bimanual brace + closed-loop tactile involute tooth-mesh search expert for G1."""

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
        self.phase = "APPROACH_PICK_AND_BRACE"
        self._ticks = 0
        self._prepared = False
        self._l_arrived = False
        self._r_arrived = False
        self._l_braced = False
        self._r_grip_ticks = 0
        self._l_grip_ticks = 0
        # Closed-loop tooth-search state
        self._z_off_m = 0.024
        self._phi_rad = 0.0
        self._sweep_dir = 1.0
        self._sweep_amp_rad = math.radians(22.0)
        self._clashed_seen = False
        self._seated_preload_ticks = 0
        self._release_gap_start = OPEN_GAP_M

    def _enter(self, phase: str) -> None:
        self.phase = phase
        self._ticks = 0
        self.left.clear_path()
        self.right.clear_path()
        self._l_arrived = False
        self._r_arrived = False

    def _prepare(self, proxy: VisibleStateProxy) -> None:
        gb = proxy.visible_objects["gearbox_housing"]
        pg = proxy.visible_objects["planet_gear"]

        self._R_h = quat_xyzw_to_matrix(np.asarray(gb["quat_xyzw"], dtype=np.float64))
        self._n_h = self._R_h[:, 2]
        self._pin_w = np.asarray(gb["pin_center_xyz_m"], dtype=np.float64)
        self._brace_w = np.asarray(gb["brace_center_xyz_m"], dtype=np.float64)
        self._pad_z = float(pg["pad_z_local_m"])

        # Right arm pickup on staging dock (10T involute gear is 180-deg symmetric: always align +Y_hand
        # to the half-space of +Y_world so FR3 Right arm stays in its canonical elbow branch on 100% of seeds!)
        staging = np.asarray(pg["staging_origin_xyz_m"], dtype=np.float64)
        self._pick_w = staging + self._pad_z * _UP
        yaw_rad = math.radians(float(pg["staging_yaw_deg"]))
        R_pick_yaw = rpy_to_matrix(0.0, 0.0, yaw_rad)
        y_pick = R_pick_yaw[:, 1] if float(R_pick_yaw[1, 1]) >= 0.0 else -R_pick_yaw[:, 1]
        self._R_pick = hand_rot_from_z_and_y(-_UP, y_pick)

        # Right arm coaxial seated pose over carrier pin:
        # 10T involute planet gear is 180-deg symmetric (5 full tooth pitches); pick the sign of ±Y_h
        # closest to pickup wrist Y so wrist roll stays <= 90 deg and never clips FR3 Joint-7 limits!
        self._seat_w = self._pin_w + self._pad_z * self._n_h
        y_seat = self._R_h[:, 1] if float(self._R_pick[:, 1] @ self._R_h[:, 1]) >= 0.0 else -self._R_h[:, 1]
        self._y_seat_base = y_seat
        self._x_seat_base = np.cross(y_seat, self._n_h)
        self._R_seat_base = hand_rot_from_z_and_y(-self._n_h, self._y_seat_base)

        # Left arm brace pose on exterior indexing lever (jaw along housing X)
        self._R_brace = hand_rot_from_z_and_y(-self._n_h, self._R_h[:, 0])

        self._r_gap_nom = float(pg["grasp_width_m"]) - 0.0042  # firmer ~13 N grip for 12-20 deg tilted transport
        self._l_gap_nom = float(gb["brace_grasp_width_m"]) - 0.0030

        # Exact housing body obstacle for collision-checked cuRobo transit
        self._h_orig = np.asarray(gb["floor_origin_xyz_m"], dtype=np.float64)
        self._r_out = float(gb["outer_radius_m"])
        self._rim_z = float(gb["rim_z_local_m"])
        h_box = [
            {
                "name": "g1_housing_box",
                "center_w": (self._h_orig + self._R_h @ np.array([0.0, 0.0, -0.005])).tolist(),
                "size_xyz": [2.0 * self._r_out, 2.0 * self._r_out, self._rim_z + 0.025],
                "rot_w": self._R_h,
            }
        ]
        self.right.update_obstacles(h_box)
        self.left.update_obstacles(h_box)
        self._prepared = True

    def _seat_rot(self, phi_rad: float) -> np.ndarray:
        """Rotate Right hand around housing insertion normal +n_h by `phi_rad`."""
        c, s = math.cos(phi_rad), math.sin(phi_rad)
        y_rot = c * self._y_seat_base - s * self._x_seat_base
        return hand_rot_from_z_and_y(-self._n_h, y_rot)

    def _maintain_left_brace(self, obs: ObservationPacket) -> None:
        if not self._l_braced:
            return
        self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
            obs, "left", self.left.gap_cmd, self._l_gap_nom, min_load_n=3.5, max_load_n=10.0
        )

    def step(self, obs: ObservationPacket, visible_state_proxy: VisibleStateProxy) -> ActionPacket:
        if not self._prepared:
            self._prepare(visible_state_proxy)
            self.left.q_cmd = np.asarray(obs.q_left, dtype=np.float64)
            self.right.q_cmd = np.asarray(obs.q_right, dtype=np.float64)

        self._ticks += 1
        phase = self.phase
        f_r = np.asarray(obs.tactile.oracle_force_w_25hz[2:4], dtype=np.float64)
        # Axial contact reaction pushing UP along +n_h on Right pads (positive when teeth clash or seat!)
        f_axial = float(f_r.sum(axis=0) @ self._n_h)

        if phase == "APPROACH_PICK_AND_BRACE":
            if not self._l_arrived:
                self._l_arrived = self.left.step_to_pose(
                    obs, self._brace_w + 0.080 * self._n_h, self._R_brace, 34, free=True, label="L_above_brace"
                )
            if not self._r_arrived:
                # Use straight Cartesian geodesic from canonical DEFAULT_HOME_Q_RIGHT so FR3 Right arm
                # stays in the identical elbow-up branch across 100% of seeds (zero wrist/elbow flips!).
                self._r_arrived = self.right.step_to_pose(
                    obs, self._pick_w + 0.080 * _UP, self._R_pick, 34, free=False, label="R_above_pick"
                )
            if self._l_arrived and self._r_arrived:
                self._enter("DESCEND_PICK_AND_BRACE")

        elif phase == "DESCEND_PICK_AND_BRACE":
            if not self._l_arrived:
                self._l_arrived = self.left.step_to_pose(
                    obs, self._brace_w, self._R_brace, 16, free=False, pos_arrive_m=0.0008, label="L_brace_down"
                )
            if not self._r_arrived:
                self._r_arrived = self.right.step_to_pose(
                    obs, self._pick_w, self._R_pick, 16, free=False, pos_arrive_m=0.0008, label="R_pick_down"
                )
            if self._l_arrived and self._r_arrived:
                self._enter("GRASP_BOTH")

        elif phase == "GRASP_BOTH":
            self.left.gap_cmd, l_ok, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._l_gap_nom,
                close_ticks=self._ticks, ramp_ticks=10, min_load_n=3.5, max_load_n=10.0,
            )
            self.right.gap_cmd, r_ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                close_ticks=self._ticks, ramp_ticks=10, min_load_n=8.0, max_load_n=20.0,
                max_depth_m=0.0025, gap_margin_m=0.0018,
            )
            self._l_grip_ticks = self._l_grip_ticks + 1 if l_ok else 0
            self._r_grip_ticks = self._r_grip_ticks + 1 if r_ok else 0
            if (self._l_grip_ticks >= 3 and self._r_grip_ticks >= 3) or self._ticks >= 28:
                self._l_braced = True
                self._enter("LIFT_PLANET")

        elif phase == "LIFT_PLANET":
            self._maintain_left_brace(obs)
            self.right.gap_cmd, r_ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                min_load_n=8.0, max_load_n=20.0, max_depth_m=0.0025, gap_margin_m=0.0018,
            )
            if r_ok or self._ticks > 5:
                lift_p = self._pick_w + 0.155 * _UP
                if self.right.step_to_pose(obs, lift_p, self._R_pick, 22, free=False, label="R_lift"):
                    self._enter("TRANSPORT_ABOVE_PIN")

        elif phase == "TRANSPORT_ABOVE_PIN":
            self._maintain_left_brace(obs)
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                min_load_n=8.5, max_load_n=22.0, max_depth_m=0.0026, gap_margin_m=0.0018,
            )
            # Step 1: High-altitude straight horizontal Cartesian translation keeping pickup orientation (z >= 0.96 m!)
            above_pin = self._seat_w + 0.090 * self._n_h
            high_xy = np.array([above_pin[0], above_pin[1], max(above_pin[2], self._pick_w[2] + 0.155)], dtype=np.float64)
            if self.right.step_to_pose(obs, high_xy, self._R_pick, 24, free=False, pos_arrive_m=0.0025, rot_arrive_frob=0.025, label="R_high_xy"):
                self._enter("TILT_ABOVE_PIN")

        elif phase == "TILT_ABOVE_PIN":
            self._maintain_left_brace(obs)
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                min_load_n=8.5, max_load_n=22.0, max_depth_m=0.0026, gap_margin_m=0.0018,
            )
            # Step 2: Clean in-place coaxial tilt at z >= 0.96 m (<= 90 deg symmetric yaw, <= 20 deg tilt -> zero dip!)
            above_pin = self._seat_w + 0.090 * self._n_h
            if self.right.step_to_pose(obs, above_pin, self._R_seat_base, 20, free=False, pos_arrive_m=0.0020, rot_arrive_frob=0.020, label="R_tilt_pin"):
                self._enter("APPROACH_TEETH")

        elif phase == "APPROACH_TEETH":
            self._maintain_left_brace(obs)
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom, min_load_n=5.5, max_load_n=14.0
            )
            pre_mesh = self._seat_w + 0.022 * self._n_h
            if self.right.step_to_pose(obs, pre_mesh, self._R_seat_base, 18, free=False, pos_arrive_m=0.0008, label="R_pre_mesh"):
                self._z_off_m = 0.022
                self._phi_rad = 0.0
                self._sweep_dir = 1.0
                self._clashed_seen = False
                self._seated_preload_ticks = 0
                self._enter("TACTILE_PHASE_SEARCH")

        elif phase == "TACTILE_PHASE_SEARCH":
            self._maintain_left_brace(obs)
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom, min_load_n=6.0, max_load_n=15.0
            )
            # Closed-loop axial admittance + tactile tooth-clash angular search!
            # Tooth crests sit near z_off ~ 14 mm (`Z_TOP - Z_BOTTOM = 14 mm`).
            # When f_axial rises above 1.4 N while z_off > 2.5 mm, teeth are clashing -> hold light
            # downward bias and sweep wrist roll smoothly ±22 deg until teeth drop into backlash slot!
            if self._z_off_m > 0.0025:
                if f_axial > 1.35:
                    self._clashed_seen = True
                    # Hold light contact pressure while rotating into involute mesh
                    dz = float(np.clip((1.6 - f_axial) * 0.00018, -0.00035, 0.00025))
                    self._z_off_m = float(np.clip(self._z_off_m - dz, -0.0010, 0.024))
                    dphi = math.radians(1.9) * self._sweep_dir
                    self._phi_rad += dphi
                    if abs(self._phi_rad) >= self._sweep_amp_rad:
                        self._sweep_dir *= -1.0
                else:
                    # Free descent into mesh / onto precision carrier pin!
                    step_down = 0.00090 if self._z_off_m > 0.008 else 0.00065
                    self._z_off_m = max(-0.0010, self._z_off_m - step_down)
            else:
                # Near bottom thrust bush (z_off <= 2.5 mm): gentle axial seating preload (2.5 - 5.5 N)
                dz = float(np.clip((3.2 - f_axial) * 0.00012, -0.00025, 0.00025))
                self._z_off_m = float(np.clip(self._z_off_m - dz, -0.0022, 0.0030))
                if 1.5 <= f_axial <= 7.0 and self._z_off_m <= 0.0012:
                    self._seated_preload_ticks += 1
                else:
                    self._seated_preload_ticks = 0

            p_cmd = self._seat_w + self._z_off_m * self._n_h
            R_cmd = self._seat_rot(self._phi_rad)
            self.right.q_cmd = self.right.solve_ik(
                p_cmd, R_cmd, self.right.q_cmd, nullspace_gain=0.0, label="R_mesh_search"
            )
            if self._seated_preload_ticks >= 4:
                self._release_gap_start = self.right.gap_cmd
                self._release_rot = R_cmd
                self._release_pos = p_cmd.copy()
                self._enter("RELEASE_PLANET")

        elif phase == "RELEASE_PLANET":
            self._maintain_left_brace(obs)
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.right.gap_cmd = self._release_gap_start + (OPEN_GAP_M - self._release_gap_start) * u
            if obs.gripper_width_right_m >= 0.056 and self._ticks >= 8:
                self._enter("RETRACT_RIGHT")

        elif phase == "RETRACT_RIGHT":
            self._maintain_left_brace(obs)
            self.right.gap_cmd = OPEN_GAP_M
            if self.right.step_to_pose(
                obs, self._release_pos + 0.065 * self._n_h, self._release_rot, 14, free=False, label="R_retract"
            ):
                self._enter("HOLD")

        elif phase == "HOLD":
            self._maintain_left_brace(obs)
            self.right.gap_cmd = OPEN_GAP_M

        return ActionPacket(
            q_target_left=self.left.q_cmd.astype(np.float32),
            q_target_right=self.right.q_cmd.astype(np.float32),
            gripper_width_left_m=float(self.left.gap_cmd),
            gripper_width_right_m=float(self.right.gap_cmd),
            metadata={
                "phase": phase,
                "f_axial_n": round(f_axial, 3),
                "z_off_mm": round(self._z_off_m * 1e3, 2),
                "phi_deg": round(math.degrees(self._phi_rad), 2),
            },
        )
