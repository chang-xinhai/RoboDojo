"""Bimanual Tactile-Probing Dovetail & Locking Wedge Expert for F5 (Q2 Fitting Flagship).

Strictly non-privileged: observes ONLY `ObservationPacket` and `VisibleStateProxy`.
Does NOT know the hidden `slide_dir in {-1, +1}`!
  1. Right arm picks up the fluted maple dovetail tenon from its staging stand and inserts it
     straight into the visually symmetric front mortise opening (`+X_mouth`).
  2. Right arm actively probes `+Y_mouth` purely via GelSight Mini lateral contact force:
     - Hard resistance (`> 3.5 N`) within `4.5 mm` => internal blind stop wall => `discovered_dir = -1`.
     - Free glide past `8.5 mm` => internal dovetail rail open => `discovered_dir = +1`.
  3. Right arm slides the tenon `40 mm` home behind the hidden retention flange, releases (tenon
     rests stably on the internal rail shelf), and retracts cleanly clear of the workspace.
  4. Left arm picks up the tapered crimson/walnut locking wedge, aligns to the vacated opposite
     entry bay (`y = -discovered_dir * 16 mm`), drives it straight home under tactile seating
     admittance (`6-10 N`), releases, and retracts cleanly for the `20 N` pull-out test!
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...core.contracts import ActionPacket, ObservationPacket, VisibleStateProxy
from ...planner.curobo_v2_planner import CuRoboV2ArmPlanner
from ...robot.fr3_duo_builder import DEFAULT_HOME_Q_LEFT, DEFAULT_HOME_Q_RIGHT
from ...robot.kinematics import quat_xyzw_to_matrix
from ..bimanual_utils import (
    OPEN_GAP_M,
    ArmMotionDriver,
    hand_rot_from_z_and_y,
    regulate_bilateral_pinch,
    smooth5,
)

_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class F5BlindDovetailExpertController:
    """Strictly isolated bimanual tactile probing & wedge-locking expert for F5."""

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
        self.phase = "R_APPROACH_TENON"
        self._ticks = 0
        self._prepared = False
        self._grip_ticks = 0
        self._discovered_dir: Optional[int] = None
        self._probe_y_m = 0.0
        self._slide_y_m = 0.0
        self._wedge_x_m = -0.055
        self._wedge_seat_ticks = 0
        self._release_gap_start = OPEN_GAP_M
        self._wall_hits = 0

    def _enter(self, phase: str) -> None:
        self.phase = phase
        self._ticks = 0
        self.left.clear_path()
        self.right.clear_path()
        self._grip_ticks = 0

    def _prepare(self, proxy: VisibleStateProxy) -> None:
        mb = proxy.visible_objects["mortise_beam"]
        tn = proxy.visible_objects["dovetail_tenon"]
        wg = proxy.visible_objects["locking_wedge"]

        self._mouth_p = np.asarray(mb["mouth_xyz_m"], dtype=np.float64)
        self._R_m = quat_xyzw_to_matrix(np.asarray(mb["quat_xyzw"], dtype=np.float64))
        self._stroke = float(mb["stroke_m"])
        self._key_off = float(mb["key_offset_m"])

        # Tenon staging
        p_t0 = np.asarray(tn["staging_origin_xyz_m"], dtype=np.float64)
        R_t0 = quat_xyzw_to_matrix(np.asarray(tn["staging_quat_xyzw"], dtype=np.float64))
        self._t_tcp_loc = np.asarray(tn["tcp_local_m"], dtype=np.float64)
        self._t_pick_p = p_t0 + R_t0 @ self._t_tcp_loc
        self._R_t_pick = hand_rot_from_z_and_y(-_UP, R_t0[:, 1])
        self._R_t_mouth = hand_rot_from_z_and_y(-_UP, self._R_m[:, 1])
        self._t_gap_nom = float(tn["grasp_width_m"]) - 0.0048  # 36 - 4.8 = 31.2 mm (firm grip eliminates droop!)

        # Wedge staging: grasp 10 mm forward on the [-96, -66] grip block (closer to COM!) with firm 20 N pinch
        # so the cantilevered 138 mm wedge stays dead-level without drooping in the 4.25 mm elastomer!
        p_w0 = np.asarray(wg["staging_origin_xyz_m"], dtype=np.float64)
        R_w0 = quat_xyzw_to_matrix(np.asarray(wg["staging_quat_xyzw"], dtype=np.float64))
        self._w_tcp_loc = np.asarray(wg["tcp_local_m"], dtype=np.float64) + np.array([0.010, 0.0, 0.0], dtype=np.float64)
        self._w_pick_p = p_w0 + R_w0 @ self._w_tcp_loc
        self._R_w_pick = hand_rot_from_z_and_y(-_UP, R_w0[:, 1])
        self._R_w_mouth = hand_rot_from_z_and_y(-_UP, self._R_m[:, 1])
        # Slight 6-deg nose-up carry attitude to offset cantilevered blade elastic pitch
        import math as _math
        from ...robot.kinematics import rpy_to_matrix as _rpy
        self._R_w_carry = self._R_m @ _rpy(0.0, -_math.radians(6.0), 0.0) @ hand_rot_from_z_and_y(-_UP, np.array([0.0, 1.0, 0.0]))
        self._w_gap_nom = float(wg["grasp_width_m"]) - 0.0056  # 32 - 5.6 = 26.4 mm (~20 N high-stiffness pinch!)
        self._tenon_z_comp = 0.0018  # Exact +1.8 mm droop offset (enters ±18 mm mouth dead-center!)
        self._wedge_z_comp = 0.0025  # Exact +2.5 mm droop offset for wedge key bed!
        self._ins_x_m = -0.115

        # Mortise obstacle cuboid for cuRobo collision-checked transit
        m_obs = [
            {
                "name": "f5_mortise_shroud",
                "center_w": (self._mouth_p + self._R_m @ np.array([0.058, 0.0, 0.010])).tolist(),
                "size_xyz": [0.116, 0.282, 0.080],
                "rot_w": self._R_m,
            }
        ]
        self.right.update_obstacles(m_obs)
        self.left.update_obstacles(m_obs)
        self._prepared = True

    def _tenon_tcp_world(self, x_loc: float, y_loc: float, z_loc: float = 0.0) -> np.ndarray:
        return self._mouth_p + self._R_m @ (np.array([x_loc, y_loc, z_loc], dtype=np.float64) + self._t_tcp_loc)

    def _wedge_tcp_world(self, x_loc: float, y_loc: float, z_loc: float = 0.0) -> np.ndarray:
        return self._mouth_p + self._R_m @ (np.array([x_loc, y_loc, z_loc], dtype=np.float64) + self._w_tcp_loc)

    def step(self, obs: ObservationPacket, visible_state_proxy: VisibleStateProxy) -> ActionPacket:
        if not self._prepared:
            self._prepare(visible_state_proxy)
            self.left.q_cmd = np.asarray(obs.q_left, dtype=np.float64)
            self.right.q_cmd = np.asarray(obs.q_right, dtype=np.float64)

        self._ticks += 1
        phase = self.phase
        f_r = np.asarray(obs.tactile.oracle_force_w_25hz[2:4], dtype=np.float64)
        f_l = np.asarray(obs.tactile.oracle_force_w_25hz[0:2], dtype=np.float64)
        r_net_m = self._R_m.T @ f_r.sum(axis=0)  # net reaction force on Right pads in mortise frame
        l_net_m = self._R_m.T @ f_l.sum(axis=0)  # net reaction force on Left pads in mortise frame

        if phase == "R_APPROACH_TENON":
            if self.right.step_to_pose(obs, self._t_pick_p + 0.085 * _UP, self._R_t_pick, 30, free=True, label="R_above_t"):
                self._enter("R_DESCEND_TENON")

        elif phase == "R_DESCEND_TENON":
            if self.right.step_to_pose(obs, self._t_pick_p, self._R_t_pick, 14, free=False, pos_arrive_m=0.0008, label="R_down_t"):
                self._enter("R_GRASP_TENON")

        elif phase == "R_GRASP_TENON":
            self.right.gap_cmd, ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._t_gap_nom,
                close_ticks=self._ticks, ramp_ticks=12, min_load_n=10.0, max_load_n=26.0,
                max_depth_m=0.0029, gap_margin_m=0.0020,
            )
            self._grip_ticks = self._grip_ticks + 1 if ok else 0
            if self._grip_ticks >= 3 or self._ticks >= 24:
                self._enter("R_LIFT_TENON")

        elif phase == "R_LIFT_TENON":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._t_gap_nom,
                min_load_n=10.0, max_load_n=26.0, max_depth_m=0.0029, gap_margin_m=0.0020,
            )
            # Lift STRAIGHT VERTICALLY UP first (zero X/Y drag off staging stand posts!)
            pre0 = self._tenon_tcp_world(-0.115, 0.0, self._tenon_z_comp)
            lift_p = np.array([self._t_pick_p[0], self._t_pick_p[1], pre0[2]], dtype=np.float64)
            if self.right.step_to_pose(obs, lift_p, self._R_t_pick, 18, free=False, label="R_lift_t"):
                self._enter("R_BACK_TENON")

        elif phase == "R_BACK_TENON":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._t_gap_nom,
                min_load_n=10.0, max_load_n=26.0, max_depth_m=0.0029, gap_margin_m=0.0020,
            )
            pre0 = self._tenon_tcp_world(-0.115, 0.0, self._tenon_z_comp)
            back_p = np.array([min(self._t_pick_p[0], pre0[0] - 0.010), self._t_pick_p[1], pre0[2]], dtype=np.float64)
            if self.right.step_to_pose(obs, back_p, self._R_t_mouth, 12, free=False, label="R_back_t"):
                self._enter("R_ALIGN_MOUTH")

        elif phase == "R_ALIGN_MOUTH":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._t_gap_nom,
                min_load_n=10.0, max_load_n=26.0, max_depth_m=0.0029, gap_margin_m=0.0020,
            )
            pre = self._tenon_tcp_world(-0.115, 0.0, self._tenon_z_comp)
            if self.right.step_to_pose(obs, pre, self._R_t_mouth, 28, free=False, pos_arrive_m=0.0012, label="R_pre_mouth"):
                self._ins_x_m = -0.115
                self._enter("R_INSERT_STRAIGHT")

        elif phase == "R_INSERT_STRAIGHT":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._t_gap_nom,
                min_load_n=11.0, max_load_n=28.0, max_depth_m=0.0030, gap_margin_m=0.0020,
            )
            # Smooth straight-in insertion pushing +3 mm into bearing-cheek stop so dovetail head is 100% seated!
            f_axial = float(-r_net_m[0])
            if self._ins_x_m < 0.0040 and not (self._ins_x_m > -0.003 and f_axial > 4.5):
                self._ins_x_m = min(0.0040, self._ins_x_m + 0.0038)
                p_cmd = self._tenon_tcp_world(self._ins_x_m, 0.0, self._tenon_z_comp * max(0.25, -self._ins_x_m / 0.115))
                self.right.q_cmd = self.right.solve_ik(
                    p_cmd, self._R_t_mouth, self.right.q_cmd, nullspace_gain=0.0, label="R_ins_step"
                )
            else:
                self._probe_y_m = 0.0
                self._wall_hits = 0
                self._discovered_dir = None
                self._enter("R_TACTILE_PROBE_DIR")

        elif phase == "R_TACTILE_PROBE_DIR":
            # Actively probe +Y_mouth purely from GelSight Mini lateral reaction force (-r_net_m[1])!
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._t_gap_nom,
                min_load_n=11.0, max_load_n=28.0, max_depth_m=0.0030, gap_margin_m=0.0020,
            )
            tcp_loc = self._R_m.T @ (np.asarray(obs.ee_pose_right_w[:3], dtype=np.float64) - self._mouth_p) - self._t_tcp_loc
            y_meas = float(tcp_loc[1])
            f_opp_pos_y = float(-r_net_m[1])  # resistance pushing -Y_mouth when probing +Y_mouth

            if f_opp_pos_y > 3.2 and y_meas < 0.0055:
                self._wall_hits += 1
            else:
                self._wall_hits = max(0, self._wall_hits - 1)

            if self._wall_hits >= 2 or (self._probe_y_m >= 0.0075 and y_meas < 0.0038):
                # Hit internal blind wall on +Y side -> hidden dovetail opens toward -Y!
                self._discovered_dir = -1
                self._slide_y_m = y_meas
                self._enter("R_SLIDE_DOVETAIL")
            elif y_meas >= 0.0085:
                # Glided freely past 8.5 mm on +Y side -> hidden dovetail opens toward +Y!
                self._discovered_dir = +1
                self._slide_y_m = y_meas
                self._enter("R_SLIDE_DOVETAIL")
            else:
                self._probe_y_m = min(0.012, self._probe_y_m + 0.00090)
                p_cmd = self._tenon_tcp_world(0.0015, self._probe_y_m, 0.0020)
                self.right.q_cmd = self.right.solve_ik(
                    p_cmd, self._R_t_mouth, self.right.q_cmd, nullspace_gain=0.0, label="R_probe_y"
                )

        elif phase == "R_SLIDE_DOVETAIL":
            assert self._discovered_dir is not None
            d = float(self._discovered_dir)
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._t_gap_nom,
                min_load_n=11.0, max_load_n=28.0, max_depth_m=0.0030, gap_margin_m=0.0020,
            )
            f_opp = float(-d * r_net_m[1])  # resistance opposing sliding along d * Y_mouth
            tcp_loc = self._R_m.T @ (np.asarray(obs.ee_pose_right_w[:3], dtype=np.float64) - self._mouth_p) - self._t_tcp_loc
            y_prog = float(d * tcp_loc[1])

            if y_prog >= self._stroke - 0.0006 or (y_prog >= self._stroke - 0.0020 and f_opp > 3.5) or self._ticks >= 65:
                self._release_gap_start = self.right.gap_cmd
                self._release_pos_r = self._tenon_tcp_world(0.0010, d * self._stroke, 0.0010)
                self._enter("R_RELEASE_TENON")
            else:
                target_y = d * (self._stroke + 0.001)
                delta = float(np.clip(target_y - self._slide_y_m, -0.0016, 0.0016))
                self._slide_y_m += delta
                p_cmd = self._tenon_tcp_world(0.0015, self._slide_y_m, 0.0015)
                self.right.q_cmd = self.right.solve_ik(
                    p_cmd, self._R_t_mouth, self.right.q_cmd, nullspace_gain=0.0, label="R_slide"
                )

        elif phase == "R_RELEASE_TENON":
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.right.gap_cmd = self._release_gap_start + (OPEN_GAP_M - self._release_gap_start) * u
            if obs.gripper_width_right_m >= 0.056 and self._ticks >= 8:
                self._enter("R_RETRACT_CLEAR")

        elif phase == "R_RETRACT_CLEAR":
            self.right.gap_cmd = OPEN_GAP_M
            up_clear = self._release_pos_r + 0.125 * _UP - 0.040 * self._R_m[:, 0]
            if self.right.step_to_pose(obs, up_clear, self._R_t_mouth, 18, free=False, label="R_clear"):
                self._enter("L_APPROACH_WEDGE")

        elif phase == "L_APPROACH_WEDGE":
            # Also smoothly park Right arm toward its safe right home pose while Left arm works!
            self.right.q_cmd = self.right.q_cmd + 0.08 * (DEFAULT_HOME_Q_RIGHT - self.right.q_cmd)
            if self.left.step_to_pose(obs, self._w_pick_p + 0.085 * _UP, self._R_w_pick, 28, free=True, label="L_above_w"):
                self._enter("L_DESCEND_WEDGE")

        elif phase == "L_DESCEND_WEDGE":
            if self.left.step_to_pose(obs, self._w_pick_p, self._R_w_pick, 14, free=False, pos_arrive_m=0.0008, label="L_down_w"):
                self._enter("L_GRASP_WEDGE")

        elif phase == "L_GRASP_WEDGE":
            # Full 14-tick smooth close to high-stiffness 26.4 mm (~20 N) pinch BEFORE lifting!
            self.left.gap_cmd, ok, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._w_gap_nom,
                close_ticks=self._ticks, ramp_ticks=14, min_load_n=17.0, max_load_n=36.0,
                max_depth_m=0.0034, gap_margin_m=0.0022,
            )
            self._grip_ticks = self._grip_ticks + 1 if (ok and self._ticks > 14) else 0
            if self._grip_ticks >= 3 or self._ticks >= 26:
                self._enter("L_LIFT_WEDGE")

        elif phase == "L_LIFT_WEDGE":
            self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._w_gap_nom,
                min_load_n=17.0, max_load_n=36.0, max_depth_m=0.0034, gap_margin_m=0.0022,
            )
            # Lift STRAIGHT VERTICALLY UP first so the 138 mm wedge blade clears the stand saddle cleanly!
            y_bay = -float(self._discovered_dir) * self._key_off
            pre_w = self._wedge_tcp_world(-0.070, y_bay, self._wedge_z_comp)
            lift_w = np.array([self._w_pick_p[0], self._w_pick_p[1], pre_w[2]], dtype=np.float64)
            if self.left.step_to_pose(obs, lift_w, self._R_w_pick, 22, free=False, label="L_lift_w"):
                self._enter("L_BACK_WEDGE")

        elif phase == "L_BACK_WEDGE":
            self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._w_gap_nom,
                min_load_n=17.0, max_load_n=36.0, max_depth_m=0.0034, gap_margin_m=0.0022,
            )
            y_bay = -float(self._discovered_dir) * self._key_off
            pre_w = self._wedge_tcp_world(-0.070, y_bay, self._wedge_z_comp)
            back_w = np.array([min(self._w_pick_p[0], pre_w[0] - 0.015), self._w_pick_p[1], pre_w[2]], dtype=np.float64)
            if self.left.step_to_pose(obs, back_w, self._R_w_carry, 14, free=False, label="L_back_w"):
                self._enter("L_ALIGN_WEDGE")

        elif phase == "L_ALIGN_WEDGE":
            assert self._discovered_dir is not None
            self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._w_gap_nom,
                min_load_n=17.0, max_load_n=36.0, max_depth_m=0.0034, gap_margin_m=0.0022,
            )
            y_bay = -float(self._discovered_dir) * self._key_off
            pre_w = self._wedge_tcp_world(-0.070, y_bay, self._wedge_z_comp)
            if self.left.step_to_pose(obs, pre_w, self._R_w_mouth, 28, free=False, pos_arrive_m=0.0012, label="L_pre_w"):
                self._wedge_x_m = -0.070
                self._wedge_seat_ticks = 0
                self._enter("L_DRIVE_WEDGE")

        elif phase == "L_DRIVE_WEDGE":
            assert self._discovered_dir is not None
            self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._w_gap_nom,
                min_load_n=17.0, max_load_n=36.0, max_depth_m=0.0034, gap_margin_m=0.0022,
            )
            y_bay = -float(self._discovered_dir) * self._key_off
            # Axial seating resistance along -X_mouth
            f_seat = float(-l_net_m[0])
            if self._wedge_x_m < -0.001:
                step_x = 0.0022 if f_seat < 5.0 else 0.0010
                self._wedge_x_m = min(0.0035, self._wedge_x_m + step_x)
            else:
                # Tactile seating force regulation into [6, 10] N window
                dx = float(np.clip((8.0 - f_seat) * 0.00022, -0.0003, 0.00045))
                self._wedge_x_m = float(np.clip(self._wedge_x_m + dx, -0.003, 0.0055))
                if f_seat >= 5.0 or self._ticks >= 55:
                    self._wedge_seat_ticks += 1
            z_w = self._wedge_z_comp * max(0.15, -self._wedge_x_m / 0.070)
            p_cmd = self._wedge_tcp_world(self._wedge_x_m, y_bay, z_w)
            self.left.q_cmd = self.left.solve_ik(
                p_cmd, self._R_w_mouth, self.left.q_cmd, nullspace_gain=0.0, label="L_drive_w"
            )
            if self._wedge_seat_ticks >= 4 or self._ticks >= 65:
                self._release_gap_start = self.left.gap_cmd
                self._release_pos_l = p_cmd.copy()
                self._enter("L_RELEASE_WEDGE")

        elif phase == "L_RELEASE_WEDGE":
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.left.gap_cmd = self._release_gap_start + (OPEN_GAP_M - self._release_gap_start) * u
            if obs.gripper_width_left_m >= 0.056 and self._ticks >= 8:
                self._enter("L_RETRACT_HOLD")

        elif phase == "L_RETRACT_HOLD":
            self.left.gap_cmd = OPEN_GAP_M
            if self.left.step_to_pose(obs, self._release_pos_l + 0.095 * _UP, self._R_w_mouth, 16, free=False, label="L_up"):
                self._enter("HOLD")

        return ActionPacket(
            q_target_left=self.left.q_cmd.astype(np.float32),
            q_target_right=self.right.q_cmd.astype(np.float32),
            gripper_width_left_m=float(self.left.gap_cmd),
            gripper_width_right_m=float(self.right.gap_cmd),
            metadata={
                "phase": phase,
                "discovered_dir": int(self._discovered_dir) if self._discovered_dir is not None else 0,
                "r_lat_y_n": round(float(r_net_m[1]), 3),
                "l_seat_x_n": round(float(-l_net_m[0]), 3),
            },
        )
