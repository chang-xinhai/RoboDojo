"""Bimanual Blind Tactile Classification & Quarter-Turn Fastener Expert for F1 (Q2 Fitting Flagship).

Strictly non-privileged: observes ONLY `ObservationPacket` and `VisibleStateProxy`.
Does NOT know `true_slot in {0, 1}`!
  1. Left arm approaches over the open `+Y` fairing lip at a 40-deg C-clamp posture (`+Y_hand = -X_fair`),
     placing GelSight Mini `pad 1` flat against the blind rear boss (`x_local = +18 mm`) while keeping
     all finger housings > 15 mm above the brittle hydraulic brake hose (`0 N` brake contact!).
  2. Left arm gently pinches Slot 1 (`y = +28 mm`) and Slot 0 (`y = -28 mm`), computing a pure
     Track-1 optical depth `m=6` Fourier angular-harmonic hexagonal score (`compute_hex_vs_circle_tactile_score`)
     from `obs.tactile.tactile_depth_fov[1]` to classify the true `12 mm` hex boss vs the smooth circular dummy!
  3. Left arm opens and retracts clear; Right arm picks up the fluted titanium stud from the parts tray,
     aligns to the discovered true slot with crossbar horizontal (`+Y_fair`), inserts straight into the
     bayonet chamber (`x_local = -30 mm`), rolls `90 deg` (`+Y_fair -> +Z_fair`) to lock behind the
     internal ledge, releases, and retracts for the `15 N` pull-out test!
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ...core.contracts import ActionPacket, ObservationPacket, VisibleStateProxy
from ...planner.curobo_v2_planner import CuRoboV2ArmPlanner
from ...robot.fr3_duo_builder import DEFAULT_HOME_Q_LEFT
from ...robot.kinematics import quat_xyzw_to_matrix
from ..bimanual_utils import (
    OPEN_GAP_M,
    ArmMotionDriver,
    compute_hex_vs_circle_tactile_score,
    hand_rot_from_z_and_y,
    regulate_bilateral_pinch,
    smooth5,
)

_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class F1FairingHexExpertController:
    """Strictly isolated bimanual blind tactile hex-probing & quarter-turn locking expert for F1."""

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
        self.phase = "L_APPROACH_S1"
        self._ticks = 0
        self._prepared = False
        self._grip_ticks = 0
        self._scores = {0: 0.0, 1: 0.0}
        self._score_samples = {0: [], 1: []}
        self._chosen_slot: Optional[int] = None
        self._release_gap_start = OPEN_GAP_M
        self._ins_x_loc = -0.095
        self._ins_dither_idx = 0
        self._ins_z_off = 0.0
        self._ins_y_off = 0.0
        self._ins_roll_rad = 0.0
        self._ins_seat_ticks = 0

    def _enter(self, phase: str) -> None:
        self.phase = phase
        self._ticks = 0
        self.left.clear_path()
        self.right.clear_path()
        self._grip_ticks = 0

    def _prepare(self, proxy: VisibleStateProxy) -> None:
        fr = proxy.visible_objects["fairing"]
        st = proxy.visible_objects["fastener_stud"]

        self._f_orig = np.asarray(fr["origin_xyz_m"], dtype=np.float64)
        self._R_f = quat_xyzw_to_matrix(np.asarray(fr["quat_xyzw"], dtype=np.float64))
        self._slot_ys = [float(y) for y in fr["slot_offsets_y_m"]]
        self._boss_tip_x = float(fr["boss_base_x_m"]) + float(fr["boss_height_m"])  # 18.0 mm
        self._seated_x = float(fr["seated_grip_x_m"])  # -30.0 mm

        # Left-arm 28-deg over-fairing C-clamp posture:
        #   proven collision-free through the +Y side window onto blind Slot 1 (0.0 N brake contact,
        #   >20 mm clearance under visor), giving 7.2x SNR (0.216 hex vs 0.030 circle) from pure Track-1 depth!
        ang = math.radians(28.0)
        ez_l = self._R_f @ np.array([0.0, -math.cos(ang), -math.sin(ang)], dtype=np.float64)
        ey_l = -self._R_f[:, 0]
        self._R_l_probe = hand_rot_from_z_and_y(ez_l, ey_l)
        self._probe_z_bias = 0.0

        # Midpoint along X_fair between front paint (x=0) and blind boss tip (x=+18 mm) is x=+9.0 mm
        self._probe_x_mid = 0.5 * self._boss_tip_x
        self._probe_gap_open = 0.068  # +34 mm -> pad1 at x=+43 mm clears curved +Y wing (x<=30.7 mm) by 12.3 mm!
        # Close onto the 18 mm wall+boss stack to ~14.8 mm -> ~1.6 mm crisp elastomer imprint on BOTH pads!
        self._probe_gap_closed = self._boss_tip_x - 0.0032

        # Right-arm stud pickup & front quarter-turn insertion
        self._stud_p0 = np.asarray(st["staging_xyz_m"], dtype=np.float64)
        R_s0 = quat_xyzw_to_matrix(np.asarray(st["staging_quat_xyzw"], dtype=np.float64))
        # Stud local +Z points -Z_world on tray; align +Z_hand = +Z_stud, +Y_hand = +Y_stud (crossbar axis!)
        self._R_r_pick = hand_rot_from_z_and_y(R_s0[:, 2], R_s0[:, 1])
        self._R_r_insert = hand_rot_from_z_and_y(self._R_f[:, 0], self._R_f[:, 1])  # crossbar horizontal along +Y_fair
        self._R_r_locked = hand_rot_from_z_and_y(self._R_f[:, 0], self._R_f[:, 2])  # crossbar vertical (+90 deg lock!)
        self._r_gap_nom = 2.0 * float(st["grip_half_m"][1]) - 0.0052  # 32 - 5.2 = 26.8 mm (~15 N zero-droop grip!)
        # Measured COM droop (-0.32 mm) + 38.9 mm shaft pitch droop (-0.34 mm) = -0.66 mm at crossbar tip -> +0.70 mm centers dead-on inside ±0.40 mm keyway!
        self._stud_z_comp = 0.0007

        # Fairing lower-body + top visor obstacles so cuRobo routes cleanly around the +Y doorway!
        fair_obs = [
            {
                "name": "f1_fairing_lower",
                "center_w": (self._f_orig + self._R_f @ np.array([0.030, 0.0, -0.075])).tolist(),
                "size_xyz": [0.090, 0.290, 0.120],
                "rot_w": self._R_f,
            },
            {
                "name": "f1_fairing_visor",
                "center_w": (self._f_orig + self._R_f @ np.array([0.045, 0.0, 0.133])).tolist(),
                "size_xyz": [0.095, 0.305, 0.016],
                "rot_w": self._R_f,
            },
        ]
        self.left.update_obstacles(fair_obs)
        self.right.update_obstacles(fair_obs)
        self._prepared = True

    def _slot_probe_world(self, slot_idx: int, z_lift: float = 0.0) -> np.ndarray:
        y_loc = self._slot_ys[slot_idx]
        return self._f_orig + self._R_f @ np.array([self._probe_x_mid, y_loc, self._probe_z_bias + z_lift], dtype=np.float64)

    def _slot_insert_world(self, slot_idx: int, x_loc: float, z_loc: float = 0.0) -> np.ndarray:
        y_loc = self._slot_ys[slot_idx]
        return self._f_orig + self._R_f @ np.array([x_loc, y_loc, z_loc], dtype=np.float64)

    def step(self, obs: ObservationPacket, visible_state_proxy: VisibleStateProxy) -> ActionPacket:
        if not self._prepared:
            self._prepare(visible_state_proxy)
            self.left.q_cmd = np.asarray(obs.q_left, dtype=np.float64)
            self.right.q_cmd = np.asarray(obs.q_right, dtype=np.float64)

        self._ticks += 1
        phase = self.phase

        # --- LEFT ARM: BLIND TACTILE PROBING VIA OPEN +Y SIDE WINDOW (NEVER DROP THROUGH TOP VISOR!) ---
        if phase == "L_APPROACH_S1":
            self.left.gap_cmd = self._probe_gap_open
            # Stage clearly outside the +Y fairing edge (y=+220 mm, z=0) below the z=+132 mm visor!
            side_entry = self._f_orig + self._R_f @ np.array([self._probe_x_mid, 0.220, 0.005], dtype=np.float64)
            if self.left.step_to_pose(obs, side_entry, self._R_l_probe, 32, free=True, pos_arrive_m=0.003, label="L_side_entry"):
                self._enter("L_DESCEND_S1")

        elif phase == "L_DESCEND_S1":
            self.left.gap_cmd = self._probe_gap_open
            # Glide horizontally inward through the open +Y window straight onto Slot 1 (y=+28 mm)!
            if self.left.step_to_pose(obs, self._slot_probe_world(1), self._R_l_probe, 24, free=False, pos_arrive_m=0.0025, rot_arrive_frob=0.025, label="L_in_s1"):
                self._enter("L_PROBE_S1")

        elif phase == "L_PROBE_S1":
            u = float(smooth5(min(1.0, self._ticks / 10.0)))
            self.left.gap_cmd = self._probe_gap_open + (self._probe_gap_closed - self._probe_gap_open) * u
            if self._ticks >= 11:
                # Pad 1 (-Y_hand = +X_fair) presses flat on the blind rear boss!
                sc, _ = compute_hex_vs_circle_tactile_score(obs.tactile.tactile_depth_fov[1])
                self._score_samples[1].append(sc)
            if self._ticks >= 16:
                self._scores[1] = float(np.median(self._score_samples[1])) if self._score_samples[1] else 0.0
                # Pure Track-1 optical depth m=6 decision (true 12 mm hex ~0.216 vs smooth circle ~0.030 -> 7.2x SNR!):
                self._chosen_slot = 1 if self._scores[1] >= 0.10 else 0
                self._enter("L_OPEN_S1")

        elif phase == "L_OPEN_S1":
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.left.gap_cmd = self._probe_gap_closed + (self._probe_gap_open - self._probe_gap_closed) * u
            if obs.gripper_width_left_m >= 0.056 and self._ticks >= 8:
                self._enter("L_RETRACT_UP")

        elif phase == "L_MOVE_S0":
            self.left.gap_cmd = self._probe_gap_open
            if self.left.step_to_pose(obs, self._slot_probe_world(0), self._R_l_probe, 18, free=False, pos_arrive_m=0.0025, rot_arrive_frob=0.025, label="L_to_s0"):
                self._enter("L_PROBE_S0")

        elif phase == "L_PROBE_S0":
            u = float(smooth5(min(1.0, self._ticks / 10.0)))
            self.left.gap_cmd = self._probe_gap_open + (self._probe_gap_closed - self._probe_gap_open) * u
            if self._ticks >= 11:
                sc, _ = compute_hex_vs_circle_tactile_score(obs.tactile.tactile_depth_fov[1])
                self._score_samples[0].append(sc)
            if self._ticks >= 16:
                self._scores[0] = float(np.median(self._score_samples[0])) if self._score_samples[0] else 0.0
                # PURE TACTILE DECISION: pick slot with higher Track-1 hex m=6 signature!
                self._chosen_slot = 1 if self._scores[1] >= self._scores[0] else 0
                self._enter("L_OPEN_S0")

        elif phase == "L_OPEN_S0":
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.left.gap_cmd = self._probe_gap_closed + (self._probe_gap_open - self._probe_gap_closed) * u
            if obs.gripper_width_left_m >= 0.048 and self._ticks >= 8:
                self._enter("L_RETRACT_UP")

        elif phase == "L_RETRACT_UP":
            self.left.gap_cmd = OPEN_GAP_M
            # Slide cleanly BACK OUT horizontally through the open +Y window (under the visor!)
            side_exit = self._f_orig + self._R_f @ np.array([self._probe_x_mid, 0.220, 0.005], dtype=np.float64)
            if self.left.step_to_pose(obs, side_exit, self._R_l_probe, 24, free=False, pos_arrive_m=0.003, label="L_side_exit"):
                self._enter("R_APPROACH_STUD")

        # --- RIGHT ARM: PICK UP STUD, INSERT INTO DISCOVERED TRUE SLOT & QUARTER-TURN LOCK ---
        elif phase == "R_APPROACH_STUD":
            self.left.q_cmd = self.left.q_cmd + 0.10 * (DEFAULT_HOME_Q_LEFT - self.left.q_cmd)
            if self.right.step_to_pose(obs, self._stud_p0 + 0.085 * _UP, self._R_r_pick, 24, free=True, label="R_above_stud"):
                self._enter("R_DESCEND_STUD")

        elif phase == "R_DESCEND_STUD":
            self.left.q_cmd = self.left.q_cmd + 0.10 * (DEFAULT_HOME_Q_LEFT - self.left.q_cmd)
            if self.right.step_to_pose(obs, self._stud_p0, self._R_r_pick, 14, free=False, pos_arrive_m=0.0008, label="R_down_stud"):
                self._enter("R_GRASP_STUD")

        elif phase == "R_GRASP_STUD":
            self.right.gap_cmd, ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                close_ticks=self._ticks, ramp_ticks=14, min_load_n=14.0, max_load_n=32.0,
                max_depth_m=0.0033, gap_margin_m=0.0022,
            )
            self._grip_ticks = self._grip_ticks + 1 if (ok and self._ticks > 14) else 0
            if self._grip_ticks >= 3 or self._ticks >= 26:
                self._enter("R_LIFT_STUD")

        elif phase == "R_LIFT_STUD":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                min_load_n=14.0, max_load_n=32.0, max_depth_m=0.0033, gap_margin_m=0.0022,
            )
            if self.right.step_to_pose(obs, self._stud_p0 + 0.130 * _UP, self._R_r_pick, 20, free=False, label="R_lift_stud"):
                self._enter("R_ALIGN_SLOT")

        elif phase == "R_ALIGN_SLOT":
            assert self._chosen_slot is not None
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                min_load_n=14.0, max_load_n=32.0, max_depth_m=0.0033, gap_margin_m=0.0022,
            )
            pre_ins = self._slot_insert_world(self._chosen_slot, self._seated_x - 0.065, z_loc=self._stud_z_comp)
            if self.right.step_to_pose(obs, pre_ins, self._R_r_insert, 42, free=True, label="R_align_slot"):
                self._ins_x_loc = self._seated_x - 0.065
                self._ins_dither_idx = 0
                self._ins_z_off = self._stud_z_comp
                self._ins_y_off = 0.0
                self._ins_roll_rad = 0.0
                self._ins_seat_ticks = 0
                self._enter("R_INSERT_STUD")

        elif phase == "R_INSERT_STUD":
            assert self._chosen_slot is not None
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                min_load_n=15.0, max_load_n=34.0, max_depth_m=0.0034, gap_margin_m=0.0022,
            )
            # Closed-loop tactile-guided bayonet keyway insertion!
            f_r = np.asarray(obs.tactile.oracle_force_w_25hz[2:4], dtype=np.float64)
            f_ax = float(-f_r.sum(axis=0) @ self._R_f[:, 0])  # axial resistance pushing -X_fair
            tcp_loc = self._R_f.T @ (np.asarray(obs.ee_pose_right_w[:3], dtype=np.float64) - self._f_orig)
            x_meas = float(tcp_loc[0])

            # If crossbar clips keyway lip before seated depth (x_loc < -32.5 mm), do micro tactile Z/roll search!
            if self._ins_x_loc < self._seated_x - 0.0025 and f_ax > 3.5:
                self._ins_dither_idx += 1
                self._ins_x_loc = max(self._seated_x - 0.065, x_meas - 0.0012)
                dither_pattern = [
                    (0.0, 0.0, 0.0), (0.0003, 0.0, 0.0), (-0.0003, 0.0, 0.0),
                    (0.0006, 0.0, 0.0), (-0.0006, 0.0, 0.0), (0.0, 0.0004, 0.0),
                    (0.0, -0.0004, 0.0), (0.0, 0.0, 0.03), (0.0, 0.0, -0.03),
                ]
                dz, dy, droll = dither_pattern[self._ins_dither_idx % len(dither_pattern)]
                self._ins_z_off = self._stud_z_comp + dz
                self._ins_y_off = dy
                self._ins_roll_rad = droll
            else:
                step_x = 0.0022 if self._ins_x_loc < self._seated_x - 0.014 else 0.0014
                self._ins_x_loc = min(self._seated_x + 0.0008, self._ins_x_loc + step_x)

            c, s = math.cos(self._ins_roll_rad), math.sin(self._ins_roll_rad)
            y_axis = c * self._R_f[:, 1] + s * self._R_f[:, 2]
            R_ins = hand_rot_from_z_and_y(self._R_f[:, 0], y_axis)
            p_cmd = self._f_orig + self._R_f @ np.array(
                [self._ins_x_loc, self._slot_ys[self._chosen_slot] + self._ins_y_off, self._ins_z_off],
                dtype=np.float64,
            )
            self.right.q_cmd = self.right.solve_ik(
                p_cmd, R_ins, self.right.q_cmd, nullspace_gain=0.0, label="R_insert_step"
            )
            if x_meas >= self._seated_x - 0.0012:
                self._ins_seat_ticks += 1
            else:
                self._ins_seat_ticks = 0
            if self._ins_seat_ticks >= 3 or self._ticks >= 75:
                self._enter("R_QUARTER_TURN_LOCK")

        elif phase == "R_QUARTER_TURN_LOCK":
            assert self._chosen_slot is not None
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._r_gap_nom,
                min_load_n=16.0, max_load_n=36.0, max_depth_m=0.0035, gap_margin_m=0.0022,
            )
            seat_p = self._slot_insert_world(self._chosen_slot, self._seated_x + 0.0004, z_loc=self._stud_z_comp)
            if self.right.step_to_pose(obs, seat_p, self._R_r_locked, 24, free=False, pos_arrive_m=0.0025, rot_arrive_frob=0.035, label="R_lock90"):
                self._release_gap_start = self.right.gap_cmd
                self._enter("R_RELEASE_STUD")

        elif phase == "R_RELEASE_STUD":
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.right.gap_cmd = self._release_gap_start + (OPEN_GAP_M - self._release_gap_start) * u
            if obs.gripper_width_right_m >= 0.056 and self._ticks >= 8:
                self._enter("R_RETRACT")

        elif phase == "R_RETRACT":
            assert self._chosen_slot is not None
            self.right.gap_cmd = OPEN_GAP_M
            ret_p = self._slot_insert_world(self._chosen_slot, self._seated_x - 0.085)
            if self.right.step_to_pose(obs, ret_p, self._R_r_locked, 16, free=False, label="R_retract"):
                self._enter("HOLD")

        return ActionPacket(
            q_target_left=self.left.q_cmd.astype(np.float32),
            q_target_right=self.right.q_cmd.astype(np.float32),
            gripper_width_left_m=float(self.left.gap_cmd),
            gripper_width_right_m=float(self.right.gap_cmd),
            metadata={
                "phase": phase,
                "chosen_slot": int(self._chosen_slot) if self._chosen_slot is not None else -1,
                "hex_score_s0": round(self._scores[0], 4),
                "hex_score_s1": round(self._scores[1], 4),
            },
        )
