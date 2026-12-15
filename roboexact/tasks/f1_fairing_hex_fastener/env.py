"""F1: Motorcycle Fairing Blind Hex Quarter-Turn Fastener (Q2 Fitting Flagship).

Physics & Benchmark Invariants:
  - Opaque racing-red motorcycle fairing completely occludes both rear mounting bosses and the
    brittle hydraulic brake hose from Head D435i & both Wrist D405 cameras (ray-cast verified!).
  - Front face presents TWO 100% visually identical `Ø16 mm` mounting bores (`y = ±28 mm`);
    behind one randomized slot (`true_slot in {0, 1}`, NEVER exposed in `VisibleStateProxy`!)
    sits a machined `12 mm` external hex boss + open bayonet chamber; behind the other sits a
    smooth `Ø12.8 mm` circular dummy boss + internal anti-turn stop key.
  - Bimanual choreography: Left arm reaches over the side fairing lip (`40 deg` C-clamp pinch)
    to feel BOTH blind rear bosses with GelSight Mini while avoiding the brittle brake line
    (`<= 2.5 N`), classifies the `12 mm` hex boss purely from Track 1 optical depth, and retracts;
    Right arm picks up the fluted titanium quarter-turn stud, inserts into the discovered slot,
    rotates `90 deg` to lock the crossbar behind the bayonet ledge, and retracts.
  - Deterministic `15.0 N` physical `-X_fair` pull-out test via `apply_substep_forces_wp` confirms
    rock-solid quarter-turn mechanical retention!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import newton
import numpy as np
import trimesh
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
def _apply_f1_pullout_force(
    stud_body_id: int,
    fx: float,
    fy: float,
    fz: float,
    active: wp.array(dtype=wp.int32),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    if active[0] != 0:
        f_cur = body_f[stud_body_id]
        body_f[stud_body_id] = wp.spatial_vector(
            f_cur[0] + fx, f_cur[1] + fy, f_cur[2] + fz, f_cur[3], f_cur[4], f_cur[5]
        )


def _make_fast_brake_tactile_mesh():
    """Lightweight watertight tube matching `f1_brake_line` for fast FlashTac BVH (USD stays full braid)."""
    cyl = trimesh.creation.cylinder(radius=assets.BRAKE_RADIUS, height=0.220, sections=24)
    # Cylinder axis along Z -> rotate to Y
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    cyl.apply_transform(T)
    return np.asarray(cyl.vertices, dtype=np.float32), np.asarray(cyl.faces, dtype=np.int32)


@register_task("f1_fairing_hex_fastener")
class F1FairingHexFastenerTask(RoboExactTask):
    task_id = "f1_fairing_hex_fastener"
    quadrant = "Q2_Fitting"

    def build_scene(
        self,
        builder: newton.ModelBuilder,
        robot_info: FR3DuoBuildInfo,
        rng: np.random.Generator,
    ) -> TaskSceneArtifacts:
        bounds = _CONFIG["difficulty"][self.difficulty]
        sample = assets.sample_poses(rng, bounds)
        self._true_slot = int(sample["true_slot"])  # PRIVATE hidden bit (0 or 1)!
        self._origin = np.asarray(sample["origin"], dtype=np.float64)
        self._rot = np.asarray(sample["rotation"], dtype=np.float64)
        self._stud_pos0 = np.asarray(sample["stud_position"], dtype=np.float64)
        self._stud_rot0 = np.asarray(sample["stud_rotation"], dtype=np.float64)
        self._tray_pos = np.array([self._stud_pos0[0], self._stud_pos0[1], _TABLE_Z], dtype=np.float64)
        self._dz_m = float(self._origin[2] - _TABLE_Z - 0.160)

        self._fairing_id, fairing_mesh, fairing_vis = assets.add_fairing_fixture(
            builder,
            origin=self._origin,
            rotation=self._rot,
            true_slot=self._true_slot,
            table_z=_TABLE_Z,
        )
        self._brake_id, _, brake_vis = assets.add_brake_line(builder, origin=self._origin, rotation=self._rot)
        self._tray_id, tray_mesh, tray_vis = assets.add_parts_tray(builder, origin=self._tray_pos)
        self._stud_id, stud_mesh, stud_vis = assets.add_fastener_stud(
            builder, position=self._stud_pos0, rotation=self._stud_rot0
        )

        # Target locked stud grip-center in world frame
        slot_y = float(assets.SLOT_OFFSETS_Y[self._true_slot])
        self._seated_stud_w = self._origin + self._rot @ np.array([assets.SEATED_GRIP_X, slot_y, 0.0])
        self._brake_center_w = self._origin + self._rot @ assets.BRAKE_OFFSET

        self._pull_active_wp: Optional[wp.array] = None
        self._pull_ticks = 0
        self._pull_start_xyz: Optional[np.ndarray] = None
        self._pull_max_disp_mm = 0.0
        self._peak_brake_force_n = 0.0
        self._left_probed_contact = False
        self._last_tick: Optional[int] = None

        brake_tac_mesh = _make_fast_brake_tactile_mesh()
        return TaskSceneArtifacts(
            tactile_body_meshes={
                self._fairing_id: fairing_mesh,
                self._brake_id: brake_tac_mesh,
                self._stud_id: stud_mesh,
            },
            pad_candidate_bodies=[
                [self._fairing_id, self._brake_id],
                [self._fairing_id, self._brake_id],
                [self._stud_id, self._fairing_id],
                [self._stud_id, self._fairing_id],
            ],
            visual_shapes=fairing_vis + brake_vis + tray_vis + stud_vis,
            tracked_body_ids=[self._stud_id],
            task_handles={
                "fairing_body_id": self._fairing_id,
                "brake_body_id": self._brake_id,
                "tray_body_id": self._tray_id,
                "stud_body_id": self._stud_id,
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
        # Pull outward along -X_fairing with 15.0 N to verify true quarter-turn bayonet lock!
        f_w = -float(_EVAL["pull_out_retention_n"]) * self._rot[:, 0]
        wp.launch(
            _apply_f1_pullout_force,
            dim=1,
            device=state.body_q.device,
            inputs=[
                int(self._stud_id),
                float(f_w[0]),
                float(f_w[1]),
                float(f_w[2]),
                self._pull_active_wp,
                state.body_f,
            ],
        )

    def get_visible_state_proxy(self, body_q_np: np.ndarray) -> VisibleStateProxy:
        # Strictly non-privileged visible geometry ONLY: NEVER leaks `true_slot`!
        return VisibleStateProxy(
            task_id=self.task_id,
            difficulty=self.difficulty,
            visible_objects={
                "fairing": {
                    "origin_xyz_m": self._origin.round(5).tolist(),
                    "quat_xyzw": matrix_to_quat_xyzw(self._rot).tolist(),
                    "slot_offsets_y_m": list(assets.SLOT_OFFSETS_Y),
                    "boss_base_x_m": float(assets.BOSS_BASE_X),
                    "boss_height_m": float(assets.BOSS_HEIGHT),
                    "seated_grip_x_m": float(assets.SEATED_GRIP_X),
                },
                "fastener_stud": {
                    "staging_xyz_m": self._stud_pos0.round(5).tolist(),
                    "staging_quat_xyzw": matrix_to_quat_xyzw(self._stud_rot0).tolist(),
                    "grip_half_m": list(assets.STUD_GRIP_HALF),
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
        p_stud = np.asarray(body_q_np[self._stud_id, :3], dtype=np.float64)
        R_stud = quat_xyzw_to_matrix(body_q_np[self._stud_id, 3:7])

        # Stud pose relative to fairing frame
        stud_loc = self._rot.T @ (p_stud - self._origin)
        slot_y = float(assets.SLOT_OFFSETS_Y[self._true_slot])
        pos_err_mm = float(np.linalg.norm(p_stud - self._seated_stud_w) * 1000.0)
        insertion_depth_mm = float((stud_loc[0] - (assets.SEATED_GRIP_X - 0.015)) * 1000.0)

        # Axial alignment: stud local +Z aligned with fairing +X
        cos_ax = float(np.clip(np.dot(R_stud[:, 2], self._rot[:, 0]), -1.0, 1.0))
        axis_err_deg = float(math.degrees(math.acos(cos_ax)))

        # Quarter-turn lock angle: crossbar is stud local +Y; locked when parallel to ±Z_fair (90 deg from +Y_fair!)
        cb_y = float(np.dot(R_stud[:, 1], self._rot[:, 1]))
        cb_z = float(np.dot(R_stud[:, 1], self._rot[:, 2]))
        lock_angle_deg = float(math.degrees(math.atan2(abs(cb_z), abs(cb_y))))
        lock_err_deg = abs(float(_EVAL["lock_angle_deg"]) - lock_angle_deg)

        # Left-arm tactile probing + brittle brake-line force safety monitor
        f_l = np.asarray(obs.tactile.oracle_force_w_25hz[0:2], dtype=np.float64)
        f_l_norm = float(np.linalg.norm(f_l[0]) + np.linalg.norm(f_l[1]))
        if f_l_norm > 0.6:
            self._left_probed_contact = True

        # Check Left TCP proximity to brittle brake line (`x_loc=45mm, z_loc=-45mm`)
        l_tcp_loc = self._rot.T @ (np.asarray(obs.ee_pose_left_w[:3], dtype=np.float64) - self._origin)
        dist_brake_m = math.hypot(float(l_tcp_loc[0] - assets.BRAKE_OFFSET[0]), float(l_tcp_loc[2] - assets.BRAKE_OFFSET[2]))
        if dist_brake_m < 0.032:
            self._peak_brake_force_n = max(self._peak_brake_force_n, f_l_norm)

        brake_violated = bool(self._peak_brake_force_n > float(_EVAL["max_brake_line_force_n"]))

        released = bool(obs.gripper_width_right_m >= 0.052)
        locked_in_true_slot = (
            not brake_violated
            and released
            and abs(float(stud_loc[1] - slot_y)) <= 0.004
            and abs(float(stud_loc[2])) <= 0.004
            and float(stud_loc[0]) >= assets.SEATED_GRIP_X - 0.0035
            and axis_err_deg <= 6.0
            and lock_err_deg <= max(float(_EVAL["lock_tolerance_deg"]), 8.0)
        )

        # Deterministic 15 N pull-out retention test once locked & released!
        if locked_in_true_slot and step_index != self._last_tick:
            if self._pull_start_xyz is None:
                self._pull_start_xyz = p_stud.copy()
                if self._pull_active_wp is not None:
                    self._pull_active_wp.fill_(1)
            self._pull_ticks += 1
            disp_out_m = float(np.dot(self._pull_start_xyz - p_stud, self._rot[:, 0]))
            self._pull_max_disp_mm = max(self._pull_max_disp_mm, max(0.0, disp_out_m * 1000.0))
        elif not locked_in_true_slot and self._pull_ticks == 0:
            if self._pull_active_wp is not None:
                self._pull_active_wp.zero_()
        self._last_tick = step_index

        pull_ok = bool(self._pull_ticks >= 6 and self._pull_max_disp_mm <= 2.0)
        success = bool(locked_in_true_slot and pull_ok and self._left_probed_contact)
        done = bool(success or brake_violated)
        failure_reason = (
            f"brake_line_force_exceeded({self._peak_brake_force_n:.2f}N > {_EVAL['max_brake_line_force_n']}N)"
            if brake_violated
            else None
        )

        return TaskEvalStatus(
            success=success,
            done=done,
            failure_reason=failure_reason,
            metrics={
                "stud_pos_err_mm": round(pos_err_mm, 3),
                "stud_x_loc_mm": round(float(stud_loc[0] * 1000.0), 2),
                "lock_angle_deg": round(lock_angle_deg, 2),
                "axis_err_deg": round(axis_err_deg, 2),
                "peak_brake_force_n": round(self._peak_brake_force_n, 3),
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
        q_fair = tuple(float(v) for v in matrix_to_quat_xyzw(self._rot))
        y_hex = float(assets.SLOT_OFFSETS_Y[self._true_slot])
        y_dum = float(assets.SLOT_OFFSETS_Y[1 - self._true_slot])
        p_hex = tuple(float(v) for v in (self._origin + self._rot @ np.array([assets.BOSS_BASE_X, y_hex, 0.0])))
        p_dum = tuple(float(v) for v in (self._origin + self._rot @ np.array([assets.BOSS_BASE_X, y_dum, 0.0])))

        def _cfg_fairing(prim) -> None:
            assets.configure_assembly_usd(prim, self._true_slot, dz_m=self._dz_m)

        return [
            {
                "name": "f1_fairing_assembly",
                "usd_path": str(usd_dir / "f1_fairing_assembly.usd"),
                "body_id": int(task_handles["fairing_body_id"]),
                "post_load_fn": _cfg_fairing,
            },
            {
                "name": "f1_hex_boss",
                "usd_path": str(usd_dir / "f1_hex_boss.usd"),
                "body_id": -1,
                "fixed_pos_w": p_hex,
                "fixed_quat_xyzw": q_fair,
            },
            {
                "name": "f1_dummy_boss",
                "usd_path": str(usd_dir / "f1_dummy_boss.usd"),
                "body_id": -1,
                "fixed_pos_w": p_dum,
                "fixed_quat_xyzw": q_fair,
            },
            {
                "name": "f1_brake_line",
                "usd_path": str(usd_dir / "f1_brake_line.usd"),
                "body_id": int(task_handles["brake_body_id"]),
            },
            {
                "name": "f1_parts_tray",
                "usd_path": str(usd_dir / "f1_parts_tray.usd"),
                "body_id": int(task_handles["tray_body_id"]),
            },
            {
                "name": "f1_fastener_stud",
                "usd_path": str(usd_dir / "f1_fastener_stud.usd"),
                "body_id": int(task_handles["stud_body_id"]),
            },
        ]

    def make_expert(self, planners=None, use_curobo: bool = True):
        from .expert_controller import F1FairingHexExpertController

        lp = planners.get("left") if isinstance(planners, dict) else None
        rp = planners.get("right") if isinstance(planners, dict) else None
        return F1FairingHexExpertController(left_planner=lp, right_planner=rp, use_curobo=use_curobo)
