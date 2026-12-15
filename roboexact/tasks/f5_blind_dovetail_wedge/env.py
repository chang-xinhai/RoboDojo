"""F5: Blind Sliding Dovetail Mortise & Bimanual Locking Wedge (Q2 Fitting Flagship).

Physics & Benchmark Invariants:
  - 100% front-symmetric opaque shrouded mortise concealing randomized internal dovetail
    slide direction (`slide_dir in {-1, +1}`, NEVER exposed in `VisibleStateProxy`!).
  - Genuine continuous skewed 15-deg dovetail undercut cam rails (zero virtual latches):
    Right arm inserts fluted maple tenon, probes hidden walls purely by GelSight Mini lateral
    force to discover `slide_dir`, slides `40 mm` home behind the retention flange, and retracts;
    Left arm drives the tapered crimson/walnut locking wedge into the vacated `-slide_dir * 16 mm`
    entry bay (`6-10 N` tactile seating force) and retracts.
  - Deterministic `20.0 N` physical pull-out test (`0.25 s`) via `apply_substep_forces_wp`:
    only holds `< 4.5 mm` when the tenon is slid into the hidden dovetail AND the locking wedge
    blocks lateral cam-out!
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
from ...robot.fr3_duo_builder import FR3DuoBuildInfo
from ...robot.kinematics import matrix_to_quat_xyzw, quat_xyzw_to_matrix
from ..base_task import RoboExactTask, TaskEvalStatus, TaskSceneArtifacts
from . import assets

_CONFIG = yaml.safe_load(Path(__file__).with_name("task.yaml").read_text(encoding="utf-8"))
_EVAL = _CONFIG["evaluation"]
_WS = _CONFIG["workspace"]
_TABLE_Z = float(_WS["table_top_z_m"])


@wp.kernel
def _apply_f5_pullout_force(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    tenon_body_id: int,
    pull_origin: wp.vec3,
    pull_dir: wp.vec3,
    force_n: float,
    max_stroke_m: float,
    active: wp.array(dtype=wp.int32),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Apply bounded-stroke 20 N physical tension-tester pull (stops cleanly after stroke limit)."""
    if active[0] != 0:
        p = wp.transform_get_translation(body_q[tenon_body_id])
        qd = body_qd[tenon_body_id]
        v = wp.vec3(qd[0], qd[1], qd[2])
        disp = wp.dot(p - pull_origin, pull_dir)
        v_pull = wp.dot(v, pull_dir)
        if disp < max_stroke_m and v_pull < 0.85:
            f_add = force_n * pull_dir
            f_cur = body_f[tenon_body_id]
            body_f[tenon_body_id] = wp.spatial_vector(
                f_cur[0] + f_add[0],
                f_cur[1] + f_add[1],
                f_cur[2] + f_add[2],
                f_cur[3],
                f_cur[4],
                f_cur[5],
            )


def _configure_f5_mortise_legs_usd(dz_m: float):
    """Seat mortise portal feet flush onto the optical bench when randomized `dz_m != 0`."""

    def _fn(root_prim) -> None:
        if abs(dz_m) < 1e-6:
            return
        from pxr import Gf, UsdGeom

        for p in root_prim.GetStage().Traverse():
            if not str(p.GetPath()).startswith(str(root_prim.GetPath())):
                continue
            if not p.IsA(UsdGeom.Mesh):
                continue
            m = UsdGeom.Mesh(p)
            pts = m.GetPointsAttr().Get()
            if not pts:
                continue
            arr = np.asarray(pts, dtype=np.float64)
            z = arr[:, 2]
            if float(z.min()) < -0.05:
                arr[:, 2] = z - float(dz_m) * np.clip((-z - 0.033) / 0.117, 0.0, 1.0)
                m.GetPointsAttr().Set([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in arr])

    return _fn


@register_task("f5_blind_dovetail_wedge")
class F5BlindDovetailWedgeTask(RoboExactTask):
    task_id = "f5_blind_dovetail_wedge"
    quadrant = "Q2_Fitting"

    def __init__(self, difficulty: str = "L1", force_pullout_without_wedge: bool = False) -> None:
        super().__init__(difficulty=difficulty)
        self.force_pullout_without_wedge = bool(force_pullout_without_wedge)

    def build_scene(
        self,
        builder: newton.ModelBuilder,
        robot_info: FR3DuoBuildInfo,
        rng: np.random.Generator,
    ) -> TaskSceneArtifacts:
        seed_int = int(rng.integers(0, 2**31 - 1))
        self._layout = assets.sample_layout(_CONFIG, self.difficulty, seed_int)
        self._slide_dir = int(self._layout["slide_dir"])  # PRIVATE hidden bit (-1 or +1)
        self._mouth_pos, self._mouth_rot = self._layout["mortise"]
        self._dz_m = float(self._mouth_pos[2] - _TABLE_Z - 0.160)

        built = assets.add_assets(builder, self._layout)
        self._mortise_id, mortise_mesh, mortise_vis = built["mortise"]
        self._tstand_id, tstand_mesh, tstand_vis = built["tenon_stand"]
        self._wstand_id, wstand_mesh, wstand_vis = built["wedge_stand"]
        self._tenon_id, tenon_mesh, tenon_vis = built["tenon"]
        self._wedge_id, wedge_mesh, wedge_vis = built["wedge"]

        # Exact target poses at lock (in world frame)
        s = float(self._slide_dir)
        self._tenon_target_w = self._mouth_pos + self._mouth_rot @ np.array([0.0, s * assets.STROKE, 0.0])
        self._wedge_target_w = self._mouth_pos + self._mouth_rot @ np.array([0.0, -s * assets.KEY_OFFSET, 0.0])

        # Pull-out test state
        self._pull_active_wp: Optional[wp.array] = None
        self._pull_started = False
        self._pull_ticks = 0
        self._pull_start_xyz: Optional[np.ndarray] = None
        self._pull_max_disp_mm = 0.0
        self._peak_wedge_seat_n = 0.0
        self._last_tick: Optional[int] = None

        return TaskSceneArtifacts(
            tactile_body_meshes={
                self._mortise_id: mortise_mesh,
                self._tenon_id: tenon_mesh,
                self._wedge_id: wedge_mesh,
            },
            pad_candidate_bodies=[
                [self._wedge_id, self._mortise_id, self._tenon_id],
                [self._wedge_id, self._mortise_id, self._tenon_id],
                [self._tenon_id, self._mortise_id],
                [self._tenon_id, self._mortise_id],
            ],
            visual_shapes=mortise_vis + tstand_vis + wstand_vis + tenon_vis + wedge_vis,
            tracked_body_ids=[self._tenon_id, self._wedge_id],
            task_handles={
                "mortise_body_id": self._mortise_id,
                "tenon_stand_body_id": self._tstand_id,
                "wedge_stand_body_id": self._wstand_id,
                "tenon_body_id": self._tenon_id,
                "wedge_body_id": self._wedge_id,
            },
        )

    def after_reset_hook(self, model: newton.Model, state_0: newton.State, solver_mjc: object) -> None:
        self._pull_active_wp = wp.zeros(1, dtype=wp.int32, device=state_0.body_q.device)

    def apply_substep_forces_wp(
        self,
        model: newton.Model,
        state: newton.State,
        control: newton.Control,
        dt: float,
    ) -> None:
        if self._pull_active_wp is None:
            return
        force_n = float(_EVAL["pull_out_force_n"])
        w6 = assets.pull_wrench(self._mouth_rot, force_n=1.0)
        p0 = self._pull_start_xyz if self._pull_start_xyz is not None else self._mouth_pos
        wp.launch(
            _apply_f5_pullout_force,
            dim=1,
            device=state.body_q.device,
            inputs=[
                state.body_q,
                state.body_qd,
                int(self._tenon_id),
                wp.vec3(float(p0[0]), float(p0[1]), float(p0[2])),
                wp.vec3(float(w6[0]), float(w6[1]), float(w6[2])),
                force_n,
                0.045,
                self._pull_active_wp,
                state.body_f,
            ],
        )

    def get_visible_state_proxy(self, body_q_np: np.ndarray) -> VisibleStateProxy:
        # Strictly symmetric visible geometry ONLY: NEVER exposes `slide_dir`!
        p_t, R_t = self._layout["tenon"]
        p_w, R_w = self._layout["wedge"]
        return VisibleStateProxy(
            task_id=self.task_id,
            difficulty=self.difficulty,
            visible_objects={
                "mortise_beam": {
                    "mouth_xyz_m": self._mouth_pos.round(5).tolist(),
                    "quat_xyzw": matrix_to_quat_xyzw(self._mouth_rot).tolist(),
                    "stroke_m": float(assets.STROKE),
                    "key_offset_m": float(assets.KEY_OFFSET),
                },
                "dovetail_tenon": {
                    "staging_origin_xyz_m": p_t.round(5).tolist(),
                    "staging_quat_xyzw": matrix_to_quat_xyzw(R_t).tolist(),
                    "tcp_local_m": assets.TENON_TCP.tolist(),
                    "grasp_width_m": float(_WS["tenon_gap_m"]),
                },
                "locking_wedge": {
                    "staging_origin_xyz_m": p_w.round(5).tolist(),
                    "staging_quat_xyzw": matrix_to_quat_xyzw(R_w).tolist(),
                    "tcp_local_m": assets.WEDGE_TCP.tolist(),
                    "grasp_width_m": float(_WS["wedge_gap_m"]),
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
        p_tenon = np.asarray(body_q_np[self._tenon_id, :3], dtype=np.float64)
        R_tenon = quat_xyzw_to_matrix(body_q_np[self._tenon_id, 3:7])
        p_wedge = np.asarray(body_q_np[self._wedge_id, :3], dtype=np.float64)
        R_wedge = quat_xyzw_to_matrix(body_q_np[self._wedge_id, 3:7])

        tenon_loc = self._mouth_rot.T @ (p_tenon - self._mouth_pos)
        wedge_loc = self._mouth_rot.T @ (p_wedge - self._mouth_pos)

        tenon_err_mm = float(np.linalg.norm(p_tenon - self._tenon_target_w) * 1000.0)
        wedge_err_mm = float(np.linalg.norm(p_wedge - self._wedge_target_w) * 1000.0)

        R_tr = self._mouth_rot.T @ R_tenon
        tenon_rot_deg = float(math.degrees(math.acos(np.clip(0.5 * (np.trace(R_tr) - 1.0), -1.0, 1.0))))
        R_wr = self._mouth_rot.T @ R_wedge
        wedge_rot_deg = float(math.degrees(math.acos(np.clip(0.5 * (np.trace(R_wr) - 1.0), -1.0, 1.0))))

        # Track Left-arm axial seating force when driving wedge near mouth
        if wedge_err_mm < 15.0:
            f_l = np.asarray(obs.tactile.oracle_force_w_25hz[0:2], dtype=np.float64)
            # Reaction pushing -X_mouth on Left pads when driving wedge along +X_mouth
            f_seat = float(f_l.sum(axis=0) @ (-self._mouth_rot[:, 0]))
            self._peak_wedge_seat_n = max(self._peak_wedge_seat_n, f_seat)

        both_released = bool(obs.gripper_width_left_m >= 0.052 and obs.gripper_width_right_m >= 0.052)
        tenon_tol_mm = float(_EVAL["tenon_pos_err_mm"])
        wedge_tol_mm = float(_EVAL["wedge_pos_err_mm"])
        rot_tol_deg = float(_EVAL["rot_err_deg"])
        wedge_seat_ok = bool(self._peak_wedge_seat_n >= float(_EVAL["wedge_seating_force_min_n"]))
        pre_pull_seated = (
            both_released
            and wedge_seat_ok
            and tenon_err_mm <= tenon_tol_mm
            and wedge_err_mm <= wedge_tol_mm
            and tenon_rot_deg <= rot_tol_deg
            and wedge_rot_deg <= rot_tol_deg
        )

        # For unkeyed Fail-Demo ablation only: trigger 20 N pull-out as soon as tenon is slid home & Right arm retracted!
        unkeyed_demo_trigger = bool(
            self.force_pullout_without_wedge
            and both_released
            and tenon_err_mm <= tenon_tol_mm + 2.0
            and float(np.linalg.norm(np.asarray(obs.ee_pose_right_w[:3]) - p_tenon)) > 0.08
        )

        # Deterministic 20 N physical pull-out retention test (0.25 s = 7 full ticks @ 25 Hz).
        # Trigger tick enables `_pull_active_wp` WITHOUT incrementing `_pull_ticks`; subsequent
        # ticks keep the load active while `both_released` holds without prematurely cancelling
        # if elastic/cam deflection transiently pushes `tenon_err_mm` past `tenon_tol_mm` (< 4.5 mm).
        req_pull_ticks = max(6, int(math.ceil(float(_EVAL["pull_out_duration_s"]) * 25.0)))
        if step_index != self._last_tick:
            if not self._pull_started:
                if pre_pull_seated or unkeyed_demo_trigger:
                    self._pull_started = True
                    self._pull_start_xyz = p_tenon.copy()
                    self._pull_ticks = 0
                    self._pull_max_disp_mm = 0.0
                    if self._pull_active_wp is not None:
                        self._pull_active_wp.fill_(1)
                elif self._pull_active_wp is not None:
                    self._pull_active_wp.zero_()
            elif self._pull_ticks < req_pull_ticks:
                if not both_released:
                    # Policy re-closed a gripper during pull-out: abort & reset test
                    self._pull_started = False
                    self._pull_ticks = 0
                    self._pull_start_xyz = None
                    self._pull_max_disp_mm = 0.0
                    if self._pull_active_wp is not None:
                        self._pull_active_wp.zero_()
                else:
                    self._pull_ticks += 1
                    assert self._pull_start_xyz is not None
                    disp_m = assets.pull_displacement_m(self._mouth_rot, self._pull_start_xyz, p_tenon[None, :])
                    self._pull_max_disp_mm = max(self._pull_max_disp_mm, disp_m * 1000.0)
                    if self._pull_ticks >= req_pull_ticks and self._pull_active_wp is not None:
                        self._pull_active_wp.zero_()
        self._last_tick = step_index

        max_pull_disp_mm = float(_EVAL["pull_out_max_displacement_mm"])
        pull_passed = bool(
            self._pull_started
            and self._pull_ticks >= req_pull_ticks
            and self._pull_max_disp_mm < max_pull_disp_mm
        )
        post_pull_geometry_ok = bool(
            both_released
            and wedge_seat_ok
            and wedge_err_mm <= wedge_tol_mm
            and tenon_rot_deg <= rot_tol_deg
            and wedge_rot_deg <= rot_tol_deg
        )
        success = bool(post_pull_geometry_ok and pull_passed)

        return TaskEvalStatus(
            success=success,
            done=success,
            metrics={
                "tenon_err_mm": round(tenon_err_mm, 3),
                "wedge_err_mm": round(wedge_err_mm, 3),
                "tenon_slide_y_mm": round(float(tenon_loc[1] * 1000.0), 2),
                "wedge_x_mm": round(float(wedge_loc[0] * 1000.0), 2),
                "peak_wedge_seat_n": round(self._peak_wedge_seat_n, 3),
                "pull_out_disp_mm": round(self._pull_max_disp_mm, 3),
                "pull_test_ticks": float(self._pull_ticks),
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
                "name": "f5_mortise_beam",
                "usd_path": str(usd_dir / "f5_mortise_beam.usd"),
                "body_id": int(task_handles["mortise_body_id"]),
                "post_load_fn": _configure_f5_mortise_legs_usd(self._dz_m),
            },
            {
                "name": "f5_tenon_stand",
                "usd_path": str(usd_dir / "f5_staging_stand.usd"),
                "body_id": int(task_handles["tenon_stand_body_id"]),
            },
            {
                "name": "f5_wedge_stand",
                "usd_path": str(usd_dir / "f5_staging_stand.usd"),
                "body_id": int(task_handles["wedge_stand_body_id"]),
            },
            {
                "name": "f5_dovetail_tenon",
                "usd_path": str(usd_dir / "f5_dovetail_tenon.usd"),
                "body_id": int(task_handles["tenon_body_id"]),
            },
            {
                "name": "f5_locking_wedge",
                "usd_path": str(usd_dir / "f5_locking_wedge.usd"),
                "body_id": int(task_handles["wedge_body_id"]),
            },
        ]

    def make_expert(self, planners=None, use_curobo: bool = True):
        from .expert_controller import F5BlindDovetailExpertController

        lp = planners.get("left") if isinstance(planners, dict) else None
        rp = planners.get("right") if isinstance(planners, dict) else None
        return F5BlindDovetailExpertController(left_planner=lp, right_planner=rp, use_curobo=use_curobo)
