"""Bimanual Blind Tactile Hex-Nut Discovery & Multi-Turn Bolt Tightening Expert for F1 (Q2 Fitting).

Strictly non-privileged: observes ONLY `ObservationPacket` and `VisibleStateProxy`.
Does NOT know `true_slot in {0, 1, 2}`!
  1. Left arm approaches the `+Y` enclosed fairing access slot (`x = [40, 84] mm`) with jaws open
     at `g = 58 mm` (`TCP_x = +18 mm`, giving `7 mm` clearance to both the `34 mm` rigid labyrinth
     baffle and the `84 mm` rear bulkhead!), and slides cleanly into the closed cavity at `y = +20 mm`.
  2. Left arm sequentially probes ALL THREE vertical blind seats (`Slot 0 -> 1 -> 2` at `z = +32, 0,
     -32 mm`), closing `pad 1` onto each rear boss while staying clear of the braided brake hose
     (`0.0 N`), and classifies the `16 mm` hex weld-nut vs smooth `Ø12.8 mm` circular cups purely
     from Track-1 GelSight Mini optical depth (`compute_hex_vs_circle_tactile_score` — combining
     `m=6` angular harmonic + larger hex footprint area!).
  3. Left arm opens back to `g = 58 mm`, withdraws straight out `+Y`, and parks safely at home.
  4. Right arm picks up the flanged hex-head titanium bolt (`18 mm` flats), inserts into the
     discovered true hole (`x = -29 mm`), and executes **3 crisp continuous `300°` screwing strokes
     (`-150° -> +150°` × 3 = `900°` = `2.5` full turns!)** with smooth `60°`-symmetric hex re-grips,
     visibly driving the bolt flange `9.0 mm` flush against the red fairing (`x = -20 mm`) before
     releasing for the `15 N` pull-out retention test!
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ...core.contracts import ActionPacket, ObservationPacket, VisibleStateProxy
from ...planner.curobo_v2_planner import CuRoboV2ArmPlanner
from ...robot.fr3_duo_builder import DEFAULT_HOME_Q_LEFT
from ...robot.kinematics import quat_xyzw_to_matrix
from ..bimanual_utils import (
    OPEN_GAP_M,
    ArmMotionDriver,
    hand_rot_from_z_and_y,
    regulate_bilateral_pinch,
    smooth5,
)

_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def compute_hex_vs_circle_tactile_score(depth_fov_m: np.ndarray) -> float:
    """Pure Track-1 optical-depth hex-nut vs smooth-circular-cup classifier (zero privilege!).

    Combines:
      1. `m = 6` angular Fourier harmonic ratio on the indented rim (hex nut has 6-fold corners
         and flats; smooth round cup is axially symmetric).
      2. Outer-annulus radial indentation signature (`16 mm` AF hex nut with `Ø14 mm` center bore
         creates a bold annular hexagonal ridge at `r in [6.5, 9.2] mm`, whereas the `Ø12.8 mm`
         solid round cup fills the center `r < 5.0 mm` and drops off past `6.4 mm`!).
    """
    d = np.asarray(depth_fov_m, dtype=np.float64)
    dmax = float(np.max(d))
    if dmax < 8e-5:
        return -1.0

    H, W = d.shape
    # GelSight Mini FOV: 18.6 mm (X/cols) x 14.3 mm (Y/rows)
    xs = np.linspace(-9.3, 9.3, W)
    ys = np.linspace(-7.15, 7.15, H)
    XX, YY = np.meshgrid(xs, ys)

    mask = d > 0.25 * dmax
    if int(mask.sum()) < 24:
        return -1.0

    cx = float(np.sum(XX[mask] * d[mask]) / np.sum(d[mask]))
    cy = float(np.sum(YY[mask] * d[mask]) / np.sum(d[mask]))
    R = np.hypot(XX - cx, YY - cy)
    TH = np.arctan2(YY - cy, XX - cx)

    # 1. Center bore vs solid center contrast (hex weld-nut has Ø14 mm open center bore -> hollow center!
    #    Dummy blank cup is solid/closed across center -> high center indentation!)
    center_mask = R < 3.6
    outer_mask = (R >= 6.4) & (R <= 9.2)
    d_center = float(np.mean(d[center_mask])) if np.any(center_mask) else 0.0
    d_outer = float(np.mean(d[outer_mask])) if np.any(outer_mask) else 0.0
    annulus_score = (d_outer - 0.55 * d_center) / max(dmax, 1e-6)

    # 2. m=6 angular harmonic of outer rim radius
    n_bins = 36
    edges = np.linspace(-math.pi, math.pi, n_bins + 1)
    r_prof = np.zeros(n_bins, dtype=np.float64)
    valid_bins = 0
    for b in range(n_bins):
        sel = mask & (TH >= edges[b]) & (TH < edges[b + 1])
        if np.any(sel):
            r_prof[b] = float(np.percentile(R[sel], 92))
            valid_bins += 1
    if valid_bins >= 24:
        r_mean = float(np.mean(r_prof[r_prof > 0]))
        r_prof = np.where(r_prof > 0, r_prof, r_mean)
        fft = np.fft.rfft(r_prof - r_mean)
        harm6 = float(abs(fft[6]) / max(r_mean * n_bins * 0.5, 1e-6))
    else:
        harm6 = 0.0

    return float(annulus_score + 4.0 * harm6)


class F1FairingHexExpertController:
    """Strictly isolated bimanual blind hex-nut discovery & multi-turn bolt screwing expert."""

    def __init__(
        self,
        left_planner: Optional[CuRoboV2ArmPlanner] = None,
        right_planner: Optional[CuRoboV2ArmPlanner] = None,
        use_curobo: bool = True,
        blind_guess_slot: Optional[int] = None,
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
        # For Fail-Demo ablation only (skip blind Left probing & blindly guess a slot!)
        self.blind_guess_slot = blind_guess_slot
        self.reset()

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()
        self.phase = "L_APPROACH_ENTRY" if self.blind_guess_slot is None else "R_APPROACH_BOLT"
        self._ticks = 0
        self._prepared = False
        self._probe_idx = 0
        self._slot_scores: List[float] = [-999.0, -999.0, -999.0]
        self._chosen_slot = int(self.blind_guess_slot) if self.blind_guess_slot is not None else 0
        self._grip_ticks = 0
        self._stroke_idx = 0
        self._stroke_count = 4  # 4 x 240 deg = 960 deg = 2.67 full turns -> 9.0 mm flush!
        self._stroke_deg = 240.0
        self._roll_start = -math.radians(120.0)
        self._cur_x_loc = -0.029
        self._cur_roll = -math.radians(120.0)
        self._release_gap_start = OPEN_GAP_M

    def _enter(self, phase: str) -> None:
        self.phase = phase
        self._ticks = 0
        self.left.clear_path()
        self.right.clear_path()
        self._grip_ticks = 0

    def _prepare(self, proxy: VisibleStateProxy) -> None:
        fg = proxy.visible_objects["fairing"]
        st = proxy.visible_objects["fastener_stud"]

        self._orig = np.asarray(fg["origin_xyz_m"], dtype=np.float64)
        self._R_f = quat_xyzw_to_matrix(np.asarray(fg["quat_xyzw"], dtype=np.float64))
        self._slot_y = float(fg["slot_y_m"])
        self._slots_z = [float(z) for z in fg["slot_offsets_z_m"]]
        self._engage_x = float(fg["engage_grip_x_m"])
        self._seated_x = float(fg["seated_grip_x_m"])
        self._pitch_m = float(fg["thread_pitch_m"])

        # Left arm C-clamp posture: +Z_hand = -Y_fair (reaches in through +Y slot!), +Y_hand = -X_fair
        # (`finger1` stays in front of x=0 fairing; `finger2` enters rear cavity through x=[40,84] slot!)
        self._R_l_probe = hand_rot_from_z_and_y(-self._R_f[:, 1], -self._R_f[:, 0])
        self._l_entry_gap = 0.058  # finger2 housing spans [47, 77] mm inside [40, 84] mm slot (7 mm margin!)
        self._l_entry_x = 0.018
        self._l_probe_x = 0.009
        self._l_probe_gap = 0.0165  # pinches front x=0 & rear boss x=+18 mm gently (~5 N!)

        # Right arm hex bolt pickup (top-down across 18 mm flats)
        p_s0 = np.asarray(st["staging_xyz_m"], dtype=np.float64)
        R_s0 = quat_xyzw_to_matrix(np.asarray(st["staging_quat_xyzw"], dtype=np.float64))
        self._bolt_pick_p = p_s0.copy()
        y_pick = R_s0[:, 1] if float(R_s0[1, 1]) >= 0.0 else -R_s0[:, 1]
        self._R_r_pick = hand_rot_from_z_and_y(-_UP, y_pick)
        self._bolt_gap_nom = float(st["grasp_width_m"]) - 0.0044  # 18.0 - 4.4 = 13.6 mm firm hex grip!

        # Right arm screwing orientation helper (+Z_hand = +X_fair, roll around +X_fair)
        self._r_droop_z_comp = 0.0005

        # Fairing enclosure obstacle for cuRobo free transit
        f_obs = [
            {
                "name": "f1_fairing_enclosure",
                "center_w": (self._orig + self._R_f @ np.array([0.044, -0.015, -0.005])).tolist(),
                "size_xyz": [0.095, 0.145, 0.185],
                "rot_w": self._R_f,
            }
        ]
        self.right.update_obstacles(f_obs)
        self._prepared = True

    def _fair_to_world(self, x: float, y: float, z: float) -> np.ndarray:
        return self._orig + self._R_f @ np.array([x, y, z], dtype=np.float64)

    def _r_bolt_rot(self, roll_rad: float) -> np.ndarray:
        """Right hand facing +X_fair with jaw axis +Y_hand rotated by `roll_rad` around +X_fair."""
        y_dir = math.cos(roll_rad) * self._R_f[:, 1] + math.sin(roll_rad) * self._R_f[:, 2]
        return hand_rot_from_z_and_y(self._R_f[:, 0], y_dir)

    def step(self, obs: ObservationPacket, visible_state_proxy: VisibleStateProxy) -> ActionPacket:
        if not self._prepared:
            self._prepare(visible_state_proxy)
            self.left.q_cmd = np.asarray(obs.q_left, dtype=np.float64)
            self.right.q_cmd = np.asarray(obs.q_right, dtype=np.float64)

        self._ticks += 1
        phase = self.phase

        # ---------------- LEFT ARM: BLIND 3-SLOT PROBE INSIDE ENCLOSED CAVITY ----------------
        if phase == "L_APPROACH_ENTRY":
            self.left.gap_cmd = self._l_entry_gap
            # Stage cleanly outside +Y side aperture (y = +110 mm, x = +18 mm, z = slot 0)
            p_entry_out = self._fair_to_world(self._l_entry_x, 0.110, self._slots_z[0])
            if self.left.step_to_pose(obs, p_entry_out, self._R_l_probe, 26, free=True, label="L_outside_slot"):
                self._probe_idx = 0
                self._enter("L_ENTER_CAVITY")

        elif phase == "L_ENTER_CAVITY":
            self.left.gap_cmd = self._l_entry_gap
            p_in = self._fair_to_world(self._l_entry_x, self._slot_y, self._slots_z[self._probe_idx])
            if self.left.step_to_pose(obs, p_in, self._R_l_probe, 16, free=False, pos_arrive_m=0.0012, label="L_enter"):
                self._enter("L_PROBE_SHIFT_IN")

        elif phase == "L_PROBE_SHIFT_IN":
            # Shift TCP inward to x=+9mm while closing gently onto rear boss (x=+18mm) & front wall (x=0mm)
            z_s = self._slots_z[self._probe_idx]
            p_probe = self._fair_to_world(self._l_probe_x, self._slot_y, z_s)
            u = float(smooth5(min(1.0, self._ticks / 10.0)))
            self.left.gap_cmd = self._l_entry_gap + (self._l_probe_gap - self._l_entry_gap) * u
            arrived = self.left.step_to_pose(obs, p_probe, self._R_l_probe, 10, free=False, pos_arrive_m=0.0012, label="L_pinch_boss")
            if arrived and self._ticks >= 10:
                self._enter("L_PROBE_READ")

        elif phase == "L_PROBE_READ":
            # Hold light bilateral contact for 4 ticks & classify rear boss purely from Track-1 GelSight Mini pad 1!
            self.left.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "left", self.left.gap_cmd, self._l_probe_gap,
                min_load_n=3.0, max_load_n=8.5, max_depth_m=0.0020, gap_margin_m=0.0015,
            )
            if self._ticks >= 4:
                score = compute_hex_vs_circle_tactile_score(obs.tactile.tactile_depth_fov[1])
                self._slot_scores[self._probe_idx] = score
                self._enter("L_PROBE_RELEASE")

        elif phase == "L_PROBE_RELEASE":
            # Open back to g=58mm and x=+18mm BEFORE moving vertically or exiting +Y aperture!
            z_s = self._slots_z[self._probe_idx]
            p_open = self._fair_to_world(self._l_entry_x, self._slot_y, z_s)
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.left.gap_cmd = self._l_probe_gap + (self._l_entry_gap - self._l_probe_gap) * u
            arrived = self.left.step_to_pose(obs, p_open, self._R_l_probe, 8, free=False, pos_arrive_m=0.0015, label="L_unpinch")
            if arrived and self._ticks >= 8:
                if self._probe_idx + 1 < len(self._slots_z):
                    self._probe_idx += 1
                    self._enter("L_NEXT_SLOT")
                else:
                    self._chosen_slot = int(np.argmax(self._slot_scores))
                    self._enter("L_EXIT_CAVITY")

        elif phase == "L_NEXT_SLOT":
            self.left.gap_cmd = self._l_entry_gap
            p_next = self._fair_to_world(self._l_entry_x, self._slot_y, self._slots_z[self._probe_idx])
            if self.left.step_to_pose(obs, p_next, self._R_l_probe, 10, free=False, pos_arrive_m=0.0012, label="L_next_z"):
                self._enter("L_PROBE_SHIFT_IN")

        elif phase == "L_EXIT_CAVITY":
            self.left.gap_cmd = self._l_entry_gap
            p_out = self._fair_to_world(self._l_entry_x, 0.110, self._slots_z[self._probe_idx])
            if self.left.step_to_pose(obs, p_out, self._R_l_probe, 14, free=False, pos_arrive_m=0.0020, label="L_exit"):
                self._enter("L_PARK_HOME")

        elif phase == "L_PARK_HOME":
            self.left.gap_cmd = OPEN_GAP_M
            self.left.q_cmd = self.left.q_cmd + 0.22 * (DEFAULT_HOME_Q_LEFT - self.left.q_cmd)
            if float(np.linalg.norm(obs.q_left - DEFAULT_HOME_Q_LEFT)) < 0.10 or self._ticks >= 16:
                self._enter("R_APPROACH_BOLT")

        # ---------------- RIGHT ARM: PICK & MULTI-TURN SCREW HEX BOLT ----------------
        elif phase == "R_APPROACH_BOLT":
            self.left.q_cmd = self.left.q_cmd + 0.12 * (DEFAULT_HOME_Q_LEFT - self.left.q_cmd)
            self.right.gap_cmd = OPEN_GAP_M
            if self.right.step_to_pose(obs, self._bolt_pick_p + 0.085 * _UP, self._R_r_pick, 30, free=True, label="R_above_bolt"):
                self._enter("R_DESCEND_BOLT")

        elif phase == "R_DESCEND_BOLT":
            if self.right.step_to_pose(obs, self._bolt_pick_p, self._R_r_pick, 14, free=False, pos_arrive_m=0.0008, label="R_down_bolt"):
                self._enter("R_GRASP_BOLT")

        elif phase == "R_GRASP_BOLT":
            self.right.gap_cmd, ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._bolt_gap_nom,
                close_ticks=self._ticks, ramp_ticks=12, min_load_n=10.0, max_load_n=24.0,
                max_depth_m=0.0028, gap_margin_m=0.0018,
            )
            self._grip_ticks = self._grip_ticks + 1 if (ok and self._ticks > 12) else 0
            if self._grip_ticks >= 3 or self._ticks >= 24:
                self._enter("R_LIFT_BOLT")

        elif phase == "R_LIFT_BOLT":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._bolt_gap_nom,
                min_load_n=10.0, max_load_n=24.0, max_depth_m=0.0028, gap_margin_m=0.0018,
            )
            if self.right.step_to_pose(obs, self._bolt_pick_p + 0.115 * _UP, self._R_r_pick, 18, free=False, label="R_lift_bolt"):
                self._enter("R_ALIGN_HOLE")

        elif phase == "R_ALIGN_HOLE":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._bolt_gap_nom,
                min_load_n=10.0, max_load_n=24.0, max_depth_m=0.0028, gap_margin_m=0.0018,
            )
            z_tgt = self._slots_z[self._chosen_slot] + self._r_droop_z_comp
            p_pre = self._fair_to_world(-0.062, self._slot_y, z_tgt)
            # On first tick of R_ALIGN_HOLE, choose a 60-deg hex-aligned roll whose FR3 joint7 sits
            # deep in the negative range (q7 <= -1.6 rad) so a full +240 deg (+4.19 rad) clockwise
            # tightening stroke NEVER hits FR3's ±3.05 rad joint7 limit or jumps IK branches!
            if self._ticks == 1:
                best_r = -math.radians(120.0)
                best_q7 = 99.0
                for deg in (-180.0, -120.0, -60.0, 0.0, 60.0, 120.0):
                    r_try = math.radians(deg)
                    try:
                        q_try = self.right.solve_ik(
                            p_pre, self._r_bolt_rot(r_try), np.asarray(obs.q_right, dtype=np.float64),
                            nullspace_gain=0.0, label="R_pick_roll"
                        )
                        if float(q_try[6]) < best_q7 and float(q_try[6]) >= -2.90:
                            best_q7 = float(q_try[6])
                            best_r = r_try
                    except Exception:
                        pass
                self._roll_start = best_r
            R_start = self._r_bolt_rot(self._roll_start)
            if self.right.step_to_pose(obs, p_pre, R_start, 28, free=True, pos_arrive_m=0.0015, rot_arrive_frob=0.020, label="R_align_hole"):
                self._enter("R_INSERT_BOLT")

        elif phase == "R_INSERT_BOLT":
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._bolt_gap_nom,
                min_load_n=10.0, max_load_n=24.0, max_depth_m=0.0028, gap_margin_m=0.0018,
            )
            z_tgt = self._slots_z[self._chosen_slot] + self._r_droop_z_comp
            p_eng = self._fair_to_world(self._engage_x + 0.0010, self._slot_y, z_tgt)
            R_start = self._r_bolt_rot(self._roll_start)
            if self.right.step_to_pose(obs, p_eng, R_start, 18, free=False, pos_arrive_m=0.0010, label="R_insert_bolt"):
                self._stroke_idx = 0
                self._cur_x_loc = self._engage_x
                self._cur_roll = self._roll_start
                # Ensure stroke fits inside FR3 joint7 physical range [+q7_now + stroke <= +2.92 rad]
                q7_now = float(obs.q_right[6])
                avail_deg = math.degrees(2.88 - q7_now)
                # Quantize to an exact 60-deg hexagonal symmetry multiple (180 or 240 deg)!
                if avail_deg >= 240.0:
                    self._stroke_deg = 240.0
                    self._stroke_count = 4  # 4 x 240 = 960 deg = 2.67 full turns!
                else:
                    self._stroke_deg = 180.0
                    self._stroke_count = 5  # 5 x 180 = 900 deg = 2.50 full turns!
                self._enter("R_SCREW_STROKE")

        elif phase == "R_SCREW_STROKE":
            # Smooth branch-locked continuous clockwise tightening stroke (180 or 240 deg)!
            self.right.gap_cmd, _, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._bolt_gap_nom,
                min_load_n=11.0, max_load_n=26.0, max_depth_m=0.0029, gap_margin_m=0.0018,
            )
            stroke_ticks = 20
            u = float(smooth5(min(1.0, self._ticks / float(stroke_ticks))))
            roll_now = self._roll_start + math.radians(self._stroke_deg) * u
            dx_per_stroke = self._pitch_m * (self._stroke_deg / 360.0)
            x_start = min(self._seated_x, self._engage_x + self._stroke_idx * dx_per_stroke)
            x_end = min(self._seated_x, self._engage_x + (self._stroke_idx + 1) * dx_per_stroke)
            x_now = x_start + (x_end - x_start) * u
            self._cur_x_loc = x_now
            self._cur_roll = roll_now

            z_tgt = self._slots_z[self._chosen_slot] + self._r_droop_z_comp
            p_cmd = self._fair_to_world(x_now, self._slot_y, z_tgt)
            R_cmd = self._r_bolt_rot(roll_now)
            self.right.q_cmd = self.right.solve_ik(
                p_cmd, R_cmd, self.right.q_cmd, nullspace_gain=0.0, allow_branch_jump=False, label="R_screw"
            )
            if self._ticks >= stroke_ticks:
                self._release_gap_start = self.right.gap_cmd
                # In wrong-slot fail demo, 1 full stroke already shows the head stuck 9 mm proud!
                max_strokes = 1 if self.blind_guess_slot is not None else self._stroke_count
                if self._stroke_idx + 1 < max_strokes:
                    self._enter("R_REGRIP_OPEN")
                else:
                    self._enter("R_RELEASE_BOLT")

        elif phase == "R_REGRIP_OPEN":
            # Open jaws to 44 mm (clears 20.8 mm hex corners cleanly!) while holding current X
            u = float(smooth5(min(1.0, self._ticks / 5.0)))
            self.right.gap_cmd = self._release_gap_start + (0.044 - self._release_gap_start) * u
            if self._ticks >= 5:
                self._enter("R_REGRIP_REWIND")

        elif phase == "R_REGRIP_REWIND":
            # Rewind wrist cleanly back to _roll_start (-k * 60 deg -> lands DEAD FLUSH on hex flats!)
            self.right.gap_cmd = 0.044
            rew_ticks = 12
            u = float(smooth5(min(1.0, self._ticks / float(rew_ticks))))
            roll_now = self._roll_start + math.radians(self._stroke_deg) * (1.0 - u)
            z_tgt = self._slots_z[self._chosen_slot] + self._r_droop_z_comp
            p_cmd = self._fair_to_world(self._cur_x_loc, self._slot_y, z_tgt)
            self.right.q_cmd = self.right.solve_ik(
                p_cmd, self._r_bolt_rot(roll_now), self.right.q_cmd,
                nullspace_gain=0.0, allow_branch_jump=False, label="R_rewind"
            )
            if self._ticks >= rew_ticks:
                self._enter("R_REGRIP_CLOSE")

        elif phase == "R_REGRIP_CLOSE":
            self.right.gap_cmd, ok, _, _ = regulate_bilateral_pinch(
                obs, "right", self.right.gap_cmd, self._bolt_gap_nom,
                close_ticks=self._ticks, ramp_ticks=6, min_load_n=10.0, max_load_n=24.0,
                max_depth_m=0.0028, gap_margin_m=0.0018,
            )
            self._grip_ticks = self._grip_ticks + 1 if (ok and self._ticks > 5) else 0
            if self._grip_ticks >= 2 or self._ticks >= 11:
                self._stroke_idx += 1
                self._enter("R_SCREW_STROKE")

        elif phase == "R_RELEASE_BOLT":
            u = float(smooth5(min(1.0, self._ticks / 8.0)))
            self.right.gap_cmd = self._release_gap_start + (OPEN_GAP_M - self._release_gap_start) * u
            if obs.gripper_width_right_m >= 0.056 and self._ticks >= 8:
                self._enter("R_RETRACT")

        elif phase == "R_RETRACT":
            self.right.gap_cmd = OPEN_GAP_M
            z_tgt = self._slots_z[self._chosen_slot] + self._r_droop_z_comp
            p_ret = self._fair_to_world(-0.085, self._slot_y, z_tgt)
            if self.right.step_to_pose(obs, p_ret, self._r_bolt_rot(self._cur_roll), 16, free=False, label="R_retract"):
                self._enter("HOLD")

        return ActionPacket(
            q_target_left=self.left.q_cmd.astype(np.float32),
            q_target_right=self.right.q_cmd.astype(np.float32),
            gripper_width_left_m=float(self.left.gap_cmd),
            gripper_width_right_m=float(self.right.gap_cmd),
            metadata={
                "phase": phase,
                "chosen_slot": int(self._chosen_slot),
                "stroke_idx": int(self._stroke_idx),
                "slot_scores": [round(float(s), 3) for s in self._slot_scores],
            },
        )
