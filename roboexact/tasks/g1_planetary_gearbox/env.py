"""G1: Inclined Industrial Planetary Gearbox Involute Meshing (Q1 Geometry Flagship).

Physics & Benchmark Invariants:
  - True `m = 4.5 mm` involute planetary gearset (`8T` sun, `10T` planet, `28T` internal ring,
    `R_orbit = 40.5 mm`, `0.90 mm` backlash) inclined `5 / 12 / 20 deg` (`L1 / L2 / L3`).
  - Guaranteed initial tooth-on-tooth clash (`planet_error_deg in ±[12, 18] deg` + random `theta_sun`);
    pure `Look-Plan-Move` jams axially on the tooth crests; closed-loop tactile/torque phase search
    drops the planet teeth cleanly into simultaneous sun + ring mesh on the precision carrier pin.
  - Bimanual: Left arm braces the exterior indexing handle while Right arm inserts & meshes the planet.
  - Post-release physical `0.05 N*m` virtual mesh torque test via `apply_substep_forces_wp` confirms
    genuine mechanical tooth engagement (planet does not spin freely under torque).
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
def _apply_planet_mesh_torque(
    planet_body_id: int,
    tx: float,
    ty: float,
    tz: float,
    active: wp.array(dtype=wp.int32),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    if active[0] != 0:
        f_cur = body_f[planet_body_id]
        body_f[planet_body_id] = wp.spatial_vector(
            f_cur[0], f_cur[1], f_cur[2], f_cur[3] + tx, f_cur[4] + ty, f_cur[5] + tz
        )


def _configure_g1_cradle_usd(tilt_deg: float):
    """Align `/Asset/Cradle` plinth flat on the optical bench for any inclination angle."""

    def _fn(root_prim) -> None:
        from pxr import Gf, UsdGeom

        cradle = root_prim.GetChild("Cradle")
        if not cradle or not cradle.IsValid():
            return
        xf = UsdGeom.Xformable(cradle)
        ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        if "xformOp:rotateXYZ" in ops:
            ops["xformOp:rotateXYZ"].Set(Gf.Vec3f(-float(tilt_deg), 0.0, 0.0))
        else:
            xf.ClearXformOpOrder()
            xf.AddRotateXYZOp().Set(Gf.Vec3f(-float(tilt_deg), 0.0, 0.0))

    return _fn


@register_task("g1_planetary_gearbox")
class G1PlanetaryGearboxTask(RoboExactTask):
    task_id = "g1_planetary_gearbox"
    quadrant = "Q1_Geometry"

    def build_scene(
        self,
        builder: newton.ModelBuilder,
        robot_info: FR3DuoBuildInfo,
        rng: np.random.Generator,
    ) -> TaskSceneArtifacts:
        bounds = _CONFIG["difficulty"][self.difficulty]
        self._tilt_deg = float(bounds["tilt_deg"])
        self._tilt_rad = math.radians(self._tilt_deg)
        seed_int = int(rng.integers(0, 2**31 - 1))
        self._housing_rot, self._theta_sun, self._planet_phase_err = assets.sample_placement(seed_int, bounds)
        self._housing_origin = np.array(_WS["housing_floor_xyz_m"], dtype=np.float64)
        self._dock_origin = np.array(_WS["dock_xyz_m"], dtype=np.float64)
        self._pickup_pos = np.array(_WS["pickup_xyz_m"], dtype=np.float64)

        # Docked planet orientation: same yaw as housing PLUS randomized tooth-clash phase error!
        self._housing_yaw = math.atan2(float(self._housing_rot[1, 0]), float(self._housing_rot[0, 0]))
        self._pickup_rot = assets._rz(self._housing_yaw + self._planet_phase_err)

        self._housing_id, housing_mesh, housing_vis = assets.add_gearbox_housing(
            builder, self._housing_origin, self._housing_rot, table_z=_TABLE_Z
        )
        self._sun_id, sun_mesh, sun_vis = assets.add_sun_gear(
            builder, self._housing_origin, self._housing_rot, theta_sun=self._theta_sun
        )
        self._dock_id, dock_mesh, dock_vis = assets.add_gear_dock(builder, self._dock_origin)
        self._planet_id, planet_mesh, planet_vis = assets.add_planet_gear(
            builder, self._pickup_pos, self._pickup_rot
        )

        # World target pose of seated planet origin
        self._seated_pos_w = self._housing_origin + self._housing_rot @ assets.PIN_CENTER
        self._torque_active_wp: Optional[wp.array] = None
        self._torque_test_ticks = 0
        self._torque_start_phi: Optional[float] = None
        self._torque_max_spin_deg = 0.0
        self._peak_brace_n = 0.0
        self._post_release_hold_ticks = 0
        self._last_tick: Optional[int] = None

        return TaskSceneArtifacts(
            tactile_body_meshes={
                self._planet_id: planet_mesh,
                self._housing_id: housing_mesh,
                self._sun_id: sun_mesh,
            },
            pad_candidate_bodies=[
                [self._housing_id],
                [self._housing_id],
                [self._planet_id, self._housing_id, self._sun_id],
                [self._planet_id, self._housing_id, self._sun_id],
            ],
            visual_shapes=housing_vis + sun_vis + dock_vis + planet_vis,
            tracked_body_ids=[self._planet_id],
            task_handles={
                "housing_body_id": self._housing_id,
                "sun_body_id": self._sun_id,
                "dock_body_id": self._dock_id,
                "planet_body_id": self._planet_id,
            },
        )

    def after_reset_hook(self, model: newton.Model, state_0: newton.State, solver_mjc: object) -> None:
        self._torque_active_wp = wp.zeros(1, dtype=wp.int32, device=state_0.body_q.device)

    def apply_substep_forces_wp(
        self,
        model: newton.Model,
        state: newton.State,
        control: newton.Control,
        dt: float,
    ) -> None:
        if self._torque_active_wp is None:
            return
        tau_w = float(_EVAL["virtual_mesh_torque_nm"]) * self._housing_rot[:, 2]
        wp.launch(
            _apply_planet_mesh_torque,
            dim=1,
            device=state.body_q.device,
            inputs=[
                int(self._planet_id),
                float(tau_w[0]),
                float(tau_w[1]),
                float(tau_w[2]),
                self._torque_active_wp,
                state.body_f,
            ],
        )

    def get_visible_state_proxy(self, body_q_np: np.ndarray) -> VisibleStateProxy:
        # Exposes ONLY visually observable housing pose, brace handle, and planet staging pose
        # (does NOT expose hidden `theta_sun` micro-phase or `planet_phase_err`!).
        R_h = self._housing_rot
        brace_w = self._housing_origin + R_h @ assets.BRACE_CENTER
        pin_w = self._seated_pos_w
        return VisibleStateProxy(
            task_id=self.task_id,
            difficulty=self.difficulty,
            visible_objects={
                "gearbox_housing": {
                    "floor_origin_xyz_m": self._housing_origin.round(5).tolist(),
                    "quat_xyzw": matrix_to_quat_xyzw(R_h).tolist(),
                    "pin_center_xyz_m": pin_w.round(5).tolist(),
                    "brace_center_xyz_m": brace_w.round(5).tolist(),
                    "brace_grasp_width_m": float(_WS["left_arm"]["grasp_width_m"]),
                    "outer_radius_m": float(assets.R_OUTER),
                    "rim_z_local_m": float(assets.Z_RIM),
                },
                "planet_gear": {
                    "staging_origin_xyz_m": self._pickup_pos.round(5).tolist(),
                    "staging_yaw_deg": round(float(math.degrees(self._housing_yaw + self._planet_phase_err)), 2),
                    "pad_z_local_m": float(assets.PAD_Z),
                    "grasp_width_m": float(_WS["right_arm"]["grasp_width_m"]),
                    "stem_half_m": list(assets.STEM_HALF),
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
        pose = np.asarray(body_q_np[self._planet_id], dtype=np.float64)
        R_p = quat_xyzw_to_matrix(pose[3:7])
        R_h = self._housing_rot

        dp_w = pose[:3] - self._seated_pos_w
        dp_loc = R_h.T @ dp_w
        radial_err_mm = float(math.hypot(dp_loc[0], dp_loc[1]) * 1000.0)
        axial_err_mm = float(abs(dp_loc[2]) * 1000.0)
        pos_err_mm = float(np.linalg.norm(dp_loc) * 1000.0)

        # Axis alignment error (planet local +Z vs housing local +Z)
        cos_ax = float(np.clip(np.dot(R_p[:, 2], R_h[:, 2]), -1.0, 1.0))
        axis_err_deg = float(math.degrees(math.acos(cos_ax)))

        # Relative planet spin angle around housing +Z & kinematic mesh phase error
        R_rel = R_h.T @ R_p
        phi_p = math.atan2(float(R_rel[1, 0]), float(R_rel[0, 0]))
        phase_err_deg = float(math.degrees(assets.mesh_phase_error(phi_p, self._theta_sun)))

        speed = float(np.linalg.norm(body_qd_np[self._planet_id, :3]))

        # Left-arm bracing force during insertion
        f_l = np.asarray(obs.tactile.oracle_force_w_25hz[0:2], dtype=np.float64)
        brace_n = float(np.linalg.norm(f_l[0]) + np.linalg.norm(f_l[1])) * 0.5
        self._peak_brace_n = max(self._peak_brace_n, brace_n)

        released = bool(obs.gripper_width_right_m >= float(_EVAL["release_gap_m"]))
        seated_now = (
            released
            and pos_err_mm <= float(_EVAL["pos_err_mm"])
            and axial_err_mm <= float(_EVAL["axial_err_mm"])
            and axis_err_deg <= float(_EVAL["rot_err_deg"])
            and speed < float(_EVAL["speed_m_s"])
        )

        # Activate physical 0.05 N*m mesh torque check once planet is seated and released!
        # Note: on the trigger tick we activate `_torque_active_wp` WITHOUT incrementing
        # `_torque_test_ticks` so every counted tick has experienced a full 40 ms torque load.
        req_torque_ticks = int(_EVAL["mesh_torque_test_ticks"])
        if seated_now and step_index != self._last_tick:
            consec = self._last_tick is not None and step_index == self._last_tick + 1
            self._post_release_hold_ticks = self._post_release_hold_ticks + 1 if consec else 1
            if self._post_release_hold_ticks >= 3:
                if self._torque_start_phi is None:
                    self._torque_start_phi = phi_p
                    if self._torque_active_wp is not None:
                        self._torque_active_wp.fill_(1)
                elif self._torque_test_ticks < req_torque_ticks:
                    self._torque_test_ticks += 1
                    dphi = abs(math.degrees(math.atan2(math.sin(phi_p - self._torque_start_phi), math.cos(phi_p - self._torque_start_phi))))
                    self._torque_max_spin_deg = max(self._torque_max_spin_deg, dphi)
                    if self._torque_test_ticks >= req_torque_ticks and self._torque_active_wp is not None:
                        self._torque_active_wp.zero_()
        elif not seated_now:
            self._post_release_hold_ticks = 0
            self._torque_test_ticks = 0
            self._torque_start_phi = None
            if self._torque_active_wp is not None:
                self._torque_active_wp.zero_()
        self._last_tick = step_index

        mesh_torque_ok = bool(
            self._torque_test_ticks >= req_torque_ticks
            and self._torque_max_spin_deg <= float(_EVAL["mesh_torque_max_spin_deg"])
        )
        success = bool(
            seated_now
            and self._post_release_hold_ticks >= int(_EVAL["post_release_hold_ticks"])
            and mesh_torque_ok
            and self._peak_brace_n >= float(_EVAL["min_brace_force_n"])
        )

        return TaskEvalStatus(
            success=success,
            done=success,
            metrics={
                "pos_err_mm": round(pos_err_mm, 3),
                "radial_err_mm": round(radial_err_mm, 3),
                "axial_err_mm": round(axial_err_mm, 3),
                "axis_err_deg": round(axis_err_deg, 3),
                "phase_err_deg": round(phase_err_deg, 3),
                "peak_brace_n": round(self._peak_brace_n, 3),
                "mesh_torque_spin_deg": round(self._torque_max_spin_deg, 3),
                "hold_ticks": float(self._post_release_hold_ticks),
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
                "name": "g1_gearbox_housing",
                "usd_path": str(usd_dir / "g1_gearbox_housing.usd"),
                "body_id": int(task_handles["housing_body_id"]),
                "post_load_fn": _configure_g1_cradle_usd(self._tilt_deg),
            },
            {
                "name": "g1_sun_gear",
                "usd_path": str(usd_dir / "g1_sun_gear.usd"),
                "body_id": int(task_handles["sun_body_id"]),
            },
            {
                "name": "g1_gear_dock",
                "usd_path": str(usd_dir / "g1_gear_dock.usd"),
                "body_id": int(task_handles["dock_body_id"]),
            },
            {
                "name": "g1_planet_gear",
                "usd_path": str(usd_dir / "g1_planet_gear.usd"),
                "body_id": int(task_handles["planet_body_id"]),
            },
        ]

    def make_expert(self, planners=None, use_curobo: bool = True):
        from .expert_controller import G1PlanetaryExpertController

        lp = planners.get("left") if isinstance(planners, dict) else None
        rp = planners.get("right") if isinstance(planners, dict) else None
        return G1PlanetaryExpertController(left_planner=lp, right_planner=rp, use_curobo=use_curobo)
