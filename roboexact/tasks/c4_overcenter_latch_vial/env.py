"""C4: Unbolted Snap-Latch Lab Instrument Case Beside a 6-Vial Glassware Rack (Q3 Force Flagship).

Physics & Benchmark Invariants:
  - Unbolted 1.40 kg brushed stainless-steel lab reagent analyzer case (`mu = 0.50`, static slip
    threshold `6.87 N < 11-16 N` pull) -> Left-arm bracing on the flanged `+Y` handle is 100%
    physically necessary (zero fake bracing!).
  - Exact Newton's 3rd-law 1 kHz nonlinear C1 over-center detent (`11-16 N` hidden peak at
    `s_crit in [7, 11] mm`, dropping to `0 N` over `2.5 mm` = `~8 ms` snap-through cliff) applied
    with equal-and-opposite wrenches on the slider and free instrument case via `apply_substep_forces_wp`.
  - Crowded 2×3 staggered laboratory tray of **6 dynamic free-standing `65 g` borosilicate glass
    reagent vials** (Amber / Teal / Cobalt liquid fills) directly behind the Right GelSight Mini
    recoil path (`16 / 12 / 9 mm` front-row clearance for `L1 / L2 / L3`; `38 mm` latch travel).
  - Unarrested 25 Hz open-loop pull rockets through the `8 ms` cliff and bowls over multiple glass
    bottles in a real domino cascade; 250 Hz tactile arrest stops cleanly with `0.0 N` impact across
    all 6 vials!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import newton
import numpy as np
import warp as wp
import yaml

from ...core.contracts import ObservationPacket, VisibleStateProxy
from ...env.task_registry import register_task
from ...robot.fr3_duo_builder import FR3DuoBuildInfo, HardwareDimensions
from ...robot.kinematics import quat_xyzw_to_matrix
from ..base_task import RoboExactTask, TaskEvalStatus, TaskSceneArtifacts
from . import assets

_CONFIG = yaml.safe_load(Path(__file__).with_name("task.yaml").read_text(encoding="utf-8"))
_EVAL = _CONFIG["evaluation"]
_TABLE_Z = float(_CONFIG["workspace"]["table_top_z_m"])


@wp.func
def _overcenter_force_wp(s_m: float, s_crit_m: float, f_peak_n: float) -> float:
    cliff = 0.0025
    if s_m <= 0.0 or s_m >= s_crit_m + cliff:
        return 0.0
    if s_m <= s_crit_m:
        u = s_m / s_crit_m
        return f_peak_n * u * u * (3.0 - 2.0 * u)
    v = (s_crit_m + cliff - s_m) / cliff
    return f_peak_n * v * v * (3.0 - 2.0 * v)


@wp.kernel
def _apply_c4_detent_equal_opposite_wp(
    body_q: wp.array(dtype=wp.transform),
    case_body_id: int,
    slider_body_id: int,
    tab_x: float,
    tab_y: float,
    tab_z: float,
    case_com_z: float,
    s_crit_m: float,
    f_peak_n: float,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Apply exact Newton's 3rd-law equal-and-opposite 1 kHz over-center detent wrenches.

    Opposes opening on the slider along `+Y_case` and pulls the unbolted instrument case with the
    exact opposite reaction along `-Y_case` (plus lever-arm pitch moment about the case COM).
    """
    tf_c = body_q[case_body_id]
    p_c = wp.transform_get_translation(tf_c)
    q_c = wp.transform_get_rotation(tf_c)
    p_s = wp.transform_get_translation(body_q[slider_body_id])

    u_pull = wp.quat_rotate(q_c, wp.vec3(0.0, -1.0, 0.0))
    p_tab0 = p_c + wp.quat_rotate(q_c, wp.vec3(tab_x, tab_y, tab_z))
    s_m = wp.dot(p_s - p_tab0, u_pull)
    f_resist = _overcenter_force_wp(s_m, s_crit_m, f_peak_n)
    if f_resist > 0.0:
        f_s = -f_resist * u_pull
        f_c = f_resist * u_pull
        p_com = p_c + wp.quat_rotate(q_c, wp.vec3(0.0, 0.0, case_com_z))
        r_c = p_s - p_com
        tau_c = wp.cross(r_c, f_c)

        cur_s = body_f[slider_body_id]
        body_f[slider_body_id] = wp.spatial_vector(
            cur_s[0] + f_s[0], cur_s[1] + f_s[1], cur_s[2] + f_s[2], cur_s[3], cur_s[4], cur_s[5]
        )
        cur_c = body_f[case_body_id]
        body_f[case_body_id] = wp.spatial_vector(
            cur_c[0] + f_c[0],
            cur_c[1] + f_c[1],
            cur_c[2] + f_c[2],
            cur_c[3] + tau_c[0],
            cur_c[4] + tau_c[1],
            cur_c[5] + tau_c[2],
        )


def _select_reagent_variant(fill_name: str):
    def _fn(root_prim) -> None:
        vsets = root_prim.GetVariantSets()
        if vsets.HasVariantSet("reagent"):
            vsets.GetVariantSet("reagent").SetVariantSelection(fill_name)

    return _fn


@register_task("c4_overcenter_latch_vial")
class C4OvercenterLatchVialTask(RoboExactTask):
    task_id = "c4_overcenter_latch_vial"
    quadrant = "Q3_Force"

    def __init__(self, difficulty: str = "L1", terminate_on_vial_break: bool = True) -> None:
        super().__init__(difficulty=difficulty)
        self.terminate_on_vial_break = bool(terminate_on_vial_break)

    def build_scene(
        self,
        builder: newton.ModelBuilder,
        robot_info: FR3DuoBuildInfo,
        rng: np.random.Generator,
    ) -> TaskSceneArtifacts:
        diff_cfg = _CONFIG["difficulty"][self.difficulty]
        self._vial_clearance_mm = float(diff_cfg["vial_clearance_mm"])
        self._origin = np.array(_CONFIG["workspace"]["enclosure_xyz_m"], dtype=np.float64)
        # Hidden per-episode detent parameters (NEVER exposed in VisibleStateProxy!)
        self._detent = assets.Detent.sample(rng, _CONFIG["hidden_randomization"])

        self._latch = assets.add_enclosure_and_latch(
            builder,
            origin=tuple(self._origin.tolist()),
            detent=self._detent,
        )
        self._rack = assets.add_glass_vial_rack(
            builder,
            vial_clearance_mm=self._vial_clearance_mm,
            origin=tuple(self._origin.tolist()),
        )
        self._vial_init_positions = np.asarray(self._rack.init_positions, dtype=np.float64)
        self._dims = HardwareDimensions()

        # Evaluation state
        self._peak_pull_n = 0.0
        self._peak_left_brace_n = 0.0
        self._peak_vial_impact_n = 0.0
        self._max_vial_tilt_deg = 0.0
        self._max_vial_disp_mm = 0.0
        self._max_case_disp_mm = 0.0
        self._min_housing_vial_gap_mm = 999.0
        self._max_travel_mm = 0.0
        self._prev_vial_vels = np.zeros((len(self._rack.vials), 3), dtype=np.float64)
        self._post_unlatch_hold_ticks = 0
        self._last_tick: Optional[int] = None

        enc_meshes, enc_vis = self._latch.surfaces()
        rack_meshes, rack_vis = self._rack.surfaces()
        tactile_meshes = {**enc_meshes, **rack_meshes}
        vial_ids = list(self._rack.vials)
        pad_cands = [
            [self._latch.enclosure],
            [self._latch.enclosure],
            [self._latch.slider, *vial_ids],
            [self._latch.slider, *vial_ids],
        ]
        return TaskSceneArtifacts(
            tactile_body_meshes=tactile_meshes,
            pad_candidate_bodies=pad_cands,
            visual_shapes=enc_vis + rack_vis,
            tracked_body_ids=[self._latch.enclosure, self._latch.slider, *vial_ids],
            task_handles={
                "enclosure_body_id": self._latch.enclosure,
                "slider_body_id": self._latch.slider,
                "tray_body_id": self._rack.tray,
                "vial_body_ids": vial_ids,
            },
        )

    def apply_substep_forces_wp(
        self,
        model: newton.Model,
        state: newton.State,
        control: newton.Control,
        dt: float,
    ) -> None:
        wp.launch(
            _apply_c4_detent_equal_opposite_wp,
            dim=1,
            device=state.body_q.device,
            inputs=[
                state.body_q,
                int(self._latch.enclosure),
                int(self._latch.slider),
                float(assets.TAB_CENTER[0]),
                float(assets.TAB_CENTER[1]),
                float(assets.TAB_CENTER[2]),
                float(assets.CASE_SIZE[2] * 0.5),
                float(self._detent.s_crit_m),
                float(self._detent.f_peak_n),
                state.body_f,
            ],
        )

    def get_visible_state_proxy(self, body_q_np: np.ndarray) -> VisibleStateProxy:
        # Strictly non-privileged visible geometry only: NO s_crit_m, NO f_peak_n!
        orig = self._origin
        brace_w = orig + np.array(assets.BRACE_CENTER, dtype=np.float64)
        tab_locked_w = orig + np.array(assets.TAB_CENTER, dtype=np.float64)
        rack_min = self._vial_init_positions.min(axis=0)
        rack_max = self._vial_init_positions.max(axis=0)
        return VisibleStateProxy(
            task_id=self.task_id,
            difficulty=self.difficulty,
            visible_objects={
                "enclosure": {
                    "origin_xyz_m": orig.round(5).tolist(),
                    "size_xyz_m": list(assets.CASE_SIZE),
                    "brace_center_xyz_m": brace_w.round(5).tolist(),
                    "brace_size_xyz_m": list(assets.BRACE_SIZE),
                },
                "latch_tab": {
                    "locked_center_xyz_m": tab_locked_w.round(5).tolist(),
                    "size_xyz_m": list(assets.TAB_SIZE),
                    "pull_axis_w": [0.0, -1.0, 0.0],
                    "max_travel_m": float(assets.TRAVEL),
                },
                "glass_vial": {
                    "base_xyz_m": self._vial_init_positions[1].round(5).tolist(),
                    "all_bases_xyz_m": self._vial_init_positions.round(5).tolist(),
                    "rack_bounds_xy_m": [
                        [round(float(rack_min[0] - assets.VIAL_RADIUS), 5), round(float(rack_max[0] + assets.VIAL_RADIUS), 5)],
                        [round(float(rack_min[1] - assets.VIAL_RADIUS), 5), round(float(rack_max[1] + assets.VIAL_RADIUS), 5)],
                    ],
                    "num_vials": len(self._rack.vials),
                    "radius_m": float(assets.VIAL_RADIUS),
                    "height_m": float(assets.VIAL_HEIGHT),
                    "vial_clearance_mm": float(self._vial_clearance_mm),
                },
                "table": {"top_z_m": _TABLE_Z},
            },
            workspace_bounds_xyz=((-0.20, 0.90), (-0.70, 0.70), (_TABLE_Z, 1.60)),
        )

    def evaluate(
        self,
        body_q_np: np.ndarray,
        body_qd_np: np.ndarray,
        obs: ObservationPacket,
        step_index: int,
    ) -> TaskEvalStatus:
        p_case = np.asarray(body_q_np[self._latch.enclosure, :3], dtype=np.float64)
        R_case = quat_xyzw_to_matrix(body_q_np[self._latch.enclosure, 3:7])
        p_slider = np.asarray(body_q_np[self._latch.slider, :3], dtype=np.float64)
        v_slider = np.asarray(body_qd_np[self._latch.slider, :3], dtype=np.float64)
        v_case = np.asarray(body_qd_np[self._latch.enclosure, :3], dtype=np.float64)

        u_pull = -R_case[:, 1]
        p_tab0 = p_case + R_case @ np.array(assets.TAB_CENTER, dtype=np.float64)
        s_m = float(np.dot(p_slider - p_tab0, u_pull))
        travel_mm = s_m * 1000.0
        self._max_travel_mm = max(self._max_travel_mm, travel_mm)

        case_disp_mm = float(np.linalg.norm(p_case[:2] - self._origin[:2]) * 1000.0)
        self._max_case_disp_mm = max(self._max_case_disp_mm, case_disp_mm)

        # Evaluate ALL 6 dynamic glass reagent vials!
        cur_max_tilt = 0.0
        cur_max_disp = 0.0
        n_vials_tipped = 0
        n_vials_disturbed = 0
        front_row_y = -999.0
        new_tick = step_index > 0 and self._last_tick != step_index
        for i, v_id in enumerate(self._rack.vials):
            vp = np.asarray(body_q_np[v_id], dtype=np.float64)
            Rv = quat_xyzw_to_matrix(vp[3:7])
            tilt_deg = float(math.degrees(math.acos(float(np.clip(Rv[2, 2], -1.0, 1.0)))))
            disp_mm = float(np.linalg.norm(vp[:2] - self._vial_init_positions[i, :2]) * 1000.0)
            cur_max_tilt = max(cur_max_tilt, tilt_deg)
            cur_max_disp = max(cur_max_disp, disp_mm)
            if tilt_deg >= 30.0:
                n_vials_tipped += 1
            if tilt_deg >= float(_EVAL["max_vial_tilt_deg"]) or disp_mm > float(_EVAL["max_vial_disp_mm"]):
                n_vials_disturbed += 1
            if i < 3:
                front_row_y = max(front_row_y, float(vp[1] + assets.VIAL_RADIUS))

            vv = np.asarray(body_qd_np[v_id, :3], dtype=np.float64)
            if new_tick:
                dv_xy = float(np.linalg.norm(vv[:2] - self._prev_vial_vels[i, :2]))
                if step_index >= 5 and (disp_mm > 0.25 or tilt_deg > 0.45 or float(np.linalg.norm(vv[:2])) > 0.03):
                    f_imp = assets.VIAL_MASS * dv_xy / 0.015
                    self._peak_vial_impact_n = max(self._peak_vial_impact_n, f_imp)
                self._prev_vial_vels[i] = vv

        self._max_vial_tilt_deg = max(self._max_vial_tilt_deg, cur_max_tilt)
        self._max_vial_disp_mm = max(self._max_vial_disp_mm, cur_max_disp)

        # Right-arm tactile pull resistance (250 Hz Track 3b peak captures short 8 ms snap peak!)
        f_r_250 = np.asarray(obs.tactile.oracle_force_w_250hz[:, 2:4, :], dtype=np.float64)
        pull_series = f_r_250[:, :, 1].sum(axis=1)
        cur_pull_n = float(np.max(pull_series)) if len(pull_series) else 0.0
        self._peak_pull_n = max(self._peak_pull_n, cur_pull_n)

        f_l_25 = np.asarray(obs.tactile.oracle_force_w_25hz[0:2], dtype=np.float64)
        left_brace_n = float(np.linalg.norm(f_l_25[0]) + np.linalg.norm(f_l_25[1])) * 0.5
        self._peak_left_brace_n = max(self._peak_left_brace_n, left_brace_n)

        # Signed gap between Right GelSight Mini housing -Y face and Row-1 glass vials
        tcp_r = np.asarray(obs.ee_pose_right_w[:3], dtype=np.float64)
        vial_top_z = float(self._vial_init_positions[0, 2] + assets.VIAL_HEIGHT)
        if tcp_r[2] - 0.016 < vial_top_z:
            housing_back_y = float(tcp_r[1] - 0.5 * self._dims.housing_size_x_m)
            gap_mm = (housing_back_y - front_row_y) * 1000.0
            self._min_housing_vial_gap_mm = min(self._min_housing_vial_gap_mm, gap_mm)

        # Failure immediately if ANY of the 6 glass bottles tips over or takes > 1.5 N impact!
        vial_broken = bool(
            self._max_vial_tilt_deg >= float(_EVAL["max_vial_tilt_deg"])
            or self._peak_vial_impact_n > float(_EVAL["max_vial_impact_n"])
            or self._max_vial_disp_mm > float(_EVAL["max_vial_disp_mm"])
        )

        rel_slider_speed = float(np.linalg.norm(v_slider - v_case))
        unlatched_clean = (
            not vial_broken
            and travel_mm >= float(_EVAL["min_unlatch_travel_mm"])
            and self._peak_pull_n >= float(_EVAL["min_peak_pull_force_n"])
            and self._peak_left_brace_n >= float(_EVAL["min_left_brace_force_n"])
            and rel_slider_speed < 0.012
            and obs.gripper_width_right_m >= 0.050
        )
        if not unlatched_clean:
            self._post_unlatch_hold_ticks = 0
        elif step_index != self._last_tick:
            consec = self._last_tick is not None and step_index == self._last_tick + 1
            self._post_unlatch_hold_ticks = self._post_unlatch_hold_ticks + 1 if consec else 1
        self._last_tick = step_index

        success = bool(unlatched_clean and self._post_unlatch_hold_ticks >= int(_EVAL["post_unlatch_hold_ticks"]))
        done = bool(success or (vial_broken and self.terminate_on_vial_break))
        failure_reason = None
        if vial_broken:
            failure_reason = (
                f"fragile_vials_disturbed(tipped={n_vials_tipped}/6, disturbed={n_vials_disturbed}/6, "
                f"max_tilt={self._max_vial_tilt_deg:.2f}deg, "
                f"impact={self._peak_vial_impact_n:.2f}N, disp={self._max_vial_disp_mm:.2f}mm)"
            )

        return TaskEvalStatus(
            success=success,
            done=done,
            failure_reason=failure_reason,
            metrics={
                "latch_travel_mm": round(travel_mm, 3),
                "peak_pull_force_n": round(self._peak_pull_n, 3),
                "vial_tilt_deg": round(self._max_vial_tilt_deg, 3),
                "vials_tipped": float(n_vials_tipped),
                "vials_disturbed": float(n_vials_disturbed),
                "vial_disp_mm": round(self._max_vial_disp_mm, 3),
                "peak_vial_impact_n": round(self._peak_vial_impact_n, 3),
                "case_disp_mm": round(self._max_case_disp_mm, 3),
                "min_housing_vial_gap_mm": round(min(self._min_housing_vial_gap_mm, 99.0), 3),
                "left_brace_peak_n": round(self._peak_left_brace_n, 3),
                "hold_ticks": float(self._post_unlatch_hold_ticks),
            },
        )

    def get_usd_assets(
        self,
        body_q_np: np.ndarray,
        task_handles: Dict[str, object],
    ) -> List[Dict[str, object]]:
        usd_dir = Path(__file__).resolve().parents[3] / "assets" / "usd"
        specs: List[Dict[str, object]] = [
            {
                "name": "c4_enclosure_base",
                "usd_path": str(usd_dir / "c4_enclosure_base.usd"),
                "body_id": int(task_handles["enclosure_body_id"]),
            },
            {
                "name": "c4_latch_tab",
                "usd_path": str(usd_dir / "c4_latch_tab.usd"),
                "body_id": int(task_handles["slider_body_id"]),
            },
            {
                "name": "c4_vial_tray",
                "usd_path": str(usd_dir / "c4_vial_tray.usd"),
                "body_id": int(task_handles["tray_body_id"]),
            },
        ]
        vial_ids = list(task_handles["vial_body_ids"])  # type: ignore[arg-type]
        for idx, (v_id, fill) in enumerate(zip(vial_ids, assets.RACK_FILLS)):
            specs.append(
                {
                    "name": f"c4_glass_vial_{idx}",
                    "usd_path": str(usd_dir / "c4_glass_vial.usd"),
                    "body_id": int(v_id),
                    "post_load_fn": _select_reagent_variant(fill),
                }
            )
        return specs

    def make_expert(self, planners=None, use_curobo: bool = True):
        from .expert_controller import C4OvercenterExpertController

        lp = planners.get("left") if isinstance(planners, dict) else None
        rp = planners.get("right") if isinstance(planners, dict) else None
        return C4OvercenterExpertController(left_planner=lp, right_planner=rp, use_curobo=use_curobo)
