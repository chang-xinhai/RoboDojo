"""C4: Over-Center Latch Release Beside a Fragile Borosilicate Vial (Q3 Force Flagship).

Physics & Benchmark Invariants:
  - Nonlinear C1 over-center detent force (`11-16 N` peak at hidden `s_crit in [7, 11] mm`,
    dropping sharply to `0 N` over `2.5 mm` = `~8 ms` snap-through cliff) applied at true
    1 kHz inside the CUDA-Graph-captured substep loop via `apply_substep_forces_wp`.
  - Free-standing `65 g` borosilicate glass vial sits `16 / 12 / 9 mm` (`L1 / L2 / L3`)
    directly behind the Right GelSight Mini housing recoil path (`-Y` pull axis).
  - Strictly non-privileged `VisibleStateProxy`: NEVER leaks `f_peak_n` or `s_crit_m`.
  - Deterministic physical scoring: unlatch travel >= 11.5 mm, real detent loading >= 7.5 N,
    Left-arm enclosure bracing, zero glass vial knock-over (tilt < 5.0 deg, peak impact <= 1.5 N).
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
def _apply_c4_detent_body_wrench(
    body_q: wp.array(dtype=wp.transform),
    slider_body_id: int,
    y_locked_w: float,
    s_crit_m: float,
    f_peak_n: float,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Apply exact nonlinear over-center resistance along +Y_world directly to `state.body_f[slider]`.

    Using `state.body_f` (same force-scatter path verified by FlashTac inside MJWarp) guarantees
    exact 1 kHz CUDA-Graph-safe force coupling on the prismatic `-Y` latch carriage.
    """
    tf = body_q[slider_body_id]
    p = wp.transform_get_translation(tf)
    s_m = y_locked_w - p[1]
    f_resist = _overcenter_force_wp(s_m, s_crit_m, f_peak_n)
    if f_resist > 0.0:
        # Prismatic travel is along -Y_world; resistance opposes opening along +Y_world.
        f_cur = body_f[slider_body_id]
        body_f[slider_body_id] = wp.spatial_vector(
            f_cur[0], f_cur[1] + f_resist, f_cur[2], f_cur[3], f_cur[4], f_cur[5]
        )


@register_task("c4_overcenter_latch_vial")
class C4OvercenterLatchVialTask(RoboExactTask):
    task_id = "c4_overcenter_latch_vial"
    quadrant = "Q3_Force"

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
        self._vial = assets.add_glass_vial(
            builder,
            vial_clearance_mm=self._vial_clearance_mm,
            origin=tuple(self._origin.tolist()),
        )
        self._y_locked_w = float(self._origin[1] + assets.TAB_CENTER[1])
        self._vial_init_xyz = np.array(
            assets.vial_position_m(self._vial_clearance_mm, tuple(self._origin.tolist())),
            dtype=np.float64,
        )
        self._dims = HardwareDimensions()

        # Evaluation state
        self._peak_pull_n = 0.0
        self._peak_left_brace_n = 0.0
        self._peak_vial_impact_n = 0.0
        self._min_housing_vial_gap_mm = 999.0
        self._max_travel_mm = 0.0
        self._prev_vial_vel = np.zeros(3, dtype=np.float64)
        self._post_unlatch_hold_ticks = 0
        self._last_tick: Optional[int] = None

        enc_meshes, enc_vis = self._latch.surfaces()
        vial_meshes, vial_vis = self._vial.surfaces()
        tactile_meshes = {**enc_meshes, **vial_meshes}
        # Left pads interact with enclosure brace; Right pads interact with latch tab & glass vial!
        pad_cands = [
            [self._latch.enclosure],
            [self._latch.enclosure],
            [self._latch.slider, self._vial.vial],
            [self._latch.slider, self._vial.vial],
        ]
        return TaskSceneArtifacts(
            tactile_body_meshes=tactile_meshes,
            pad_candidate_bodies=pad_cands,
            visual_shapes=enc_vis + vial_vis,
            tracked_body_ids=[self._latch.slider, self._vial.vial],
            task_handles={
                "enclosure_body_id": self._latch.enclosure,
                "slider_body_id": self._latch.slider,
                "vial_body_id": self._vial.vial,
                "pedestal_body_id": self._vial.pedestal,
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
            _apply_c4_detent_body_wrench,
            dim=1,
            device=state.body_q.device,
            inputs=[
                state.body_q,
                int(self._latch.slider),
                float(self._y_locked_w),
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
                    "base_xyz_m": self._vial_init_xyz.round(5).tolist(),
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
        p_slider = np.asarray(body_q_np[self._latch.slider, :3], dtype=np.float64)
        v_slider = np.asarray(body_qd_np[self._latch.slider, :3], dtype=np.float64)
        s_m = float(self._y_locked_w - p_slider[1])
        travel_mm = s_m * 1000.0
        self._max_travel_mm = max(self._max_travel_mm, travel_mm)

        # Vial upright & impact diagnostics
        vial_pose = np.asarray(body_q_np[self._vial.vial], dtype=np.float64)
        R_vial = quat_xyzw_to_matrix(vial_pose[3:7])
        cos_tilt = float(np.clip(R_vial[2, 2], -1.0, 1.0))
        vial_tilt_deg = float(math.degrees(math.acos(cos_tilt)))
        vial_disp_mm = float(np.linalg.norm(vial_pose[:2] - self._vial_init_xyz[:2]) * 1000.0)

        v_vial = np.asarray(body_qd_np[self._vial.vial, :3], dtype=np.float64)
        if step_index > 0 and self._last_tick != step_index:
            dv_xy = float(np.linalg.norm(v_vial[:2] - self._prev_vial_vel[:2]))
            # Lateral impact force on 65 g free-standing vial (ignores vertical floor-contact micro-jitter)
            if step_index >= 5 and (vial_disp_mm > 0.25 or vial_tilt_deg > 0.45 or float(np.linalg.norm(v_vial[:2])) > 0.03):
                f_imp = assets.VIAL_MASS * dv_xy / 0.015
                self._peak_vial_impact_n = max(self._peak_vial_impact_n, f_imp)
            self._prev_vial_vel = v_vial.copy()

        # Right-arm tactile pull resistance (250 Hz Track 3b peak captures short snap peak accurately!)
        f_r_250 = np.asarray(obs.tactile.oracle_force_w_250hz[:, 2:4, :], dtype=np.float64)
        pull_series = f_r_250[:, :, 1].sum(axis=1)  # +Y reaction on pads opposing -Y pull
        cur_pull_n = float(np.max(pull_series)) if len(pull_series) else 0.0
        self._peak_pull_n = max(self._peak_pull_n, cur_pull_n)

        f_l_25 = np.asarray(obs.tactile.oracle_force_w_25hz[0:2], dtype=np.float64)
        left_brace_n = float(np.linalg.norm(f_l_25[0]) + np.linalg.norm(f_l_25[1])) * 0.5
        self._peak_left_brace_n = max(self._peak_left_brace_n, left_brace_n)

        # Signed gap between Right GelSight Mini housing -Y face and glass vial +Y wall when near vial Z
        tcp_r = np.asarray(obs.ee_pose_right_w[:3], dtype=np.float64)
        vial_top_z = float(self._vial_init_xyz[2] + assets.VIAL_HEIGHT)
        if tcp_r[2] - 0.016 < vial_top_z:
            housing_back_y = float(tcp_r[1] - 0.5 * self._dims.housing_size_x_m)
            vial_front_y = float(vial_pose[1] + assets.VIAL_RADIUS)
            gap_mm = (housing_back_y - vial_front_y) * 1000.0
            self._min_housing_vial_gap_mm = min(self._min_housing_vial_gap_mm, gap_mm)
        else:
            gap_mm = 999.0

        # Failure immediately if fragile borosilicate vial tips over or takes > 1.5 N impact!
        vial_broken = bool(
            vial_tilt_deg >= float(_EVAL["max_vial_tilt_deg"])
            or self._peak_vial_impact_n > float(_EVAL["max_vial_impact_n"])
            or vial_disp_mm > float(_EVAL["max_vial_disp_mm"])
        )

        # Unlatched & arrested cleanly (slider past cliff, low velocity, vial intact, real peak pull verified!)
        unlatched_clean = (
            not vial_broken
            and travel_mm >= float(_EVAL["min_unlatch_travel_mm"])
            and self._peak_pull_n >= float(_EVAL["min_peak_pull_force_n"])
            and self._peak_left_brace_n >= float(_EVAL["min_left_brace_force_n"])
            and float(np.linalg.norm(v_slider)) < 0.012
            and obs.gripper_width_right_m >= 0.050
        )
        if not unlatched_clean:
            self._post_unlatch_hold_ticks = 0
        elif step_index != self._last_tick:
            consec = self._last_tick is not None and step_index == self._last_tick + 1
            self._post_unlatch_hold_ticks = self._post_unlatch_hold_ticks + 1 if consec else 1
        self._last_tick = step_index

        success = bool(unlatched_clean and self._post_unlatch_hold_ticks >= int(_EVAL["post_unlatch_hold_ticks"]))
        done = bool(success or vial_broken)
        failure_reason = None
        if vial_broken:
            failure_reason = (
                f"fragile_vial_damaged(tilt={vial_tilt_deg:.2f}deg, "
                f"impact={self._peak_vial_impact_n:.2f}N, disp={vial_disp_mm:.2f}mm)"
            )

        return TaskEvalStatus(
            success=success,
            done=done,
            failure_reason=failure_reason,
            metrics={
                "latch_travel_mm": round(travel_mm, 3),
                "max_travel_mm": round(self._max_travel_mm, 3),
                "peak_pull_force_n": round(self._peak_pull_n, 3),
                "cur_pull_force_n": round(cur_pull_n, 3),
                "vial_tilt_deg": round(vial_tilt_deg, 3),
                "vial_disp_mm": round(vial_disp_mm, 3),
                "peak_vial_impact_n": round(self._peak_vial_impact_n, 3),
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
        return [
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
                "name": "c4_vial_pedestal",
                "usd_path": str(usd_dir / "c4_vial_pedestal.usd"),
                "body_id": int(task_handles["pedestal_body_id"]),
            },
            {
                "name": "c4_glass_vial",
                "usd_path": str(usd_dir / "c4_glass_vial.usd"),
                "body_id": int(task_handles["vial_body_id"]),
            },
        ]

    def make_expert(self, planners=None, use_curobo: bool = True):
        from .expert_controller import C4OvercenterExpertController

        lp = planners.get("left") if isinstance(planners, dict) else None
        rp = planners.get("right") if isinstance(planners, dict) else None
        return C4OvercenterExpertController(left_planner=lp, right_planner=rp, use_curobo=use_curobo)
