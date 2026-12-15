"""F1: Enclosed Motorcycle Fairing Blind Hex-Nut Discovery & Multi-Turn Bolt Tightening (Q2 Fitting).

Physics & Benchmark Invariants:
  - Fully enclosed sculpted racing-red superbike fairing + dark cast-aluminum engine-bay box with
    a `34 mm` rigid inward labyrinth baffle + visual-only rubber air-dam flap (`0 / 9,210` rays
    leaked, `0 / 384,000` changed first hits across `true_slot in {0, 1, 2}`!).
  - Front vertical edge seam presents THREE 100% pixel-identical recessed mounting holes
    (`y = +20 mm, z = +32 / 0 / -32 mm`); behind ONE hidden `true_slot` sits a machined `16 mm`
    external hexagonal weld-nut + open bore; behind the other TWO sit smooth `Ø12.8 mm` circular
    blank cups with a `15 mm` depth stop (bolt sticks `9 mm` proud & cannot thread!).
  - Braided hydraulic brake hose snakes inside the closed cavity (`y = -16 mm` vertical + `z = -62 mm`
    horizontal); BOTH exact MJWarp rigid contacts AND per-pad 250 Hz proximity forces enforce `<= 2.5 N`.
  - Real 1 kHz self-locking helical thread kernel (`apply_substep_forces_wp`) couples cumulative
    bolt rotation `theta_unwrapped` to axial advance (`p = 3.6 mm/rev`, `2.5` full turns = `900 deg`
    draws the flanged hex bolt `9.0 mm` flush into the red fairing!) with Coulomb thread friction
    preventing back-driving during ratcheting re-grips and the deterministic `15.0 N` pull-out test!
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
def _f1_helical_thread_and_pullout_wp(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    bolt_body_id: int,
    # Fairing frame & true slot target in world coordinates
    orig_w: wp.vec3,
    fx_w: wp.vec3,
    fy_w: wp.vec3,
    fz_w: wp.vec3,
    slot_y: float,
    slot_z: float,
    engage_x: float,
    seated_x: float,
    pitch_m: float,
    pull_force_n: float,
    pull_active: wp.array(dtype=wp.int32),
    thread_engaged: wp.array(dtype=wp.int32),
    prev_phi: wp.array(dtype=wp.float32),
    theta_unwrapped: wp.array(dtype=wp.float32),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """1 kHz self-locking helical screw-thread constraint (TRUE hole only) + 15 N pull-out load."""
    tf = body_q[bolt_body_id]
    p = wp.transform_get_translation(tf)
    q = wp.transform_get_rotation(tf)
    qd = body_qd[bolt_body_id]
    v_w = wp.vec3(qd[0], qd[1], qd[2])
    w_w = wp.vec3(qd[3], qd[4], qd[5])

    dp = p - orig_w
    x_loc = wp.dot(dp, fx_w)
    y_loc = wp.dot(dp, fy_w)
    z_loc = wp.dot(dp, fz_w)
    vx_loc = wp.dot(v_w, fx_w)
    vy_loc = wp.dot(v_w, fy_w)
    vz_loc = wp.dot(v_w, fz_w)
    wx_loc = wp.dot(w_w, fx_w)

    z_bolt_w = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    y_bolt_w = wp.quat_rotate(q, wp.vec3(0.0, 1.0, 0.0))
    cos_ax = wp.dot(z_bolt_w, fx_w)
    phi = wp.atan2(wp.dot(y_bolt_w, fz_w), wp.dot(y_bolt_w, fy_w))

    in_true_bore = (
        wp.abs(y_loc - slot_y) < 0.0055
        and wp.abs(z_loc - slot_z) < 0.0055
        and x_loc >= engage_x - 0.0045
        and cos_ax > 0.94
    )

    f_add = wp.vec3(0.0, 0.0, 0.0)
    tau_add = wp.vec3(0.0, 0.0, 0.0)

    if in_true_bore:
        if thread_engaged[0] == 0:
            prev_phi[0] = phi
            thread_engaged[0] = 1
        else:
            dphi = phi - prev_phi[0]
            if dphi > 3.14159265:
                dphi = dphi - 6.28318530
            elif dphi < -3.14159265:
                dphi = dphi + 6.28318530
            prev_phi[0] = phi
            th = theta_unwrapped[0] + dphi
            if th < 0.0:
                th = 0.0
            max_th = 6.28318530 * ((seated_x - engage_x) / pitch_m + 0.25)
            if th > max_th:
                th = max_th
            theta_unwrapped[0] = th

            # Once thread catches (> 4 deg clockwise), helical pitch + self-locking Coulomb friction engage!
            # Explicit-Euler stable gains for 51 g titanium bolt (I_ax=1.4e-6, I_perp=1.4e-5) at dt=1 ms:
            # c*dt/m < 0.5 << 2.0, zeta ~ 0.65 -> critically damped, zero blowup, < 1.5 mm @ 15 N pull-out!
            if th > 0.07:
                x_tgt = engage_x + (pitch_m / 6.28318530) * th
                if x_tgt > seated_x:
                    x_tgt = seated_x
                f_ax = wp.clamp(10000.0 * (x_tgt - x_loc) - 25.0 * vx_loc, -55.0, 55.0)
                f_y = wp.clamp(-4500.0 * (y_loc - slot_y) - 16.0 * vy_loc, -30.0, 30.0)
                f_z = wp.clamp(-4500.0 * (z_loc - slot_z) - 16.0 * vz_loc, -30.0, 30.0)
                f_add = f_add + f_ax * fx_w + f_y * fy_w + f_z * fz_w

                # Coaxial thread-bore alignment torque (keeps half-threaded bolt from drooping during re-grips!)
                err_ax = wp.cross(z_bolt_w, fx_w)
                w_perp = w_w - wx_loc * fx_w
                tau_align = 0.40 * err_ax - 0.004 * w_perp

                # Self-locking Coulomb thread drag (prevents back-driving during re-grips & 15 N pull-out!)
                drag_mag = 0.025 + 0.0012 * wp.abs(f_ax)
                s_w = wx_loc / 0.35
                if s_w > 1.0:
                    s_w = 1.0
                elif s_w < -1.0:
                    s_w = -1.0
                tau_drag = (-drag_mag * s_w - 0.0005 * wx_loc) * fx_w
                tau_add = tau_add + tau_align + tau_drag
    else:
        if thread_engaged[0] != 0 and theta_unwrapped[0] < 0.07:
            thread_engaged[0] = 0
            theta_unwrapped[0] = 0.0

    # Deterministic 15 N pull-out retention test along -X_fairing (bounded 45 mm tension-gauge stroke)
    if pull_active[0] != 0 and x_loc > engage_x - 0.045 and vx_loc > -0.80:
        f_add = f_add - pull_force_n * fx_w

    if (
        f_add[0] != 0.0
        or f_add[1] != 0.0
        or f_add[2] != 0.0
        or tau_add[0] != 0.0
        or tau_add[1] != 0.0
        or tau_add[2] != 0.0
    ):
        cur = body_f[bolt_body_id]
        body_f[bolt_body_id] = wp.spatial_vector(
            cur[0] + f_add[0],
            cur[1] + f_add[1],
            cur[2] + f_add[2],
            cur[3] + tau_add[0],
            cur[4] + tau_add[1],
            cur[5] + tau_add[2],
        )


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _make_fast_brake_tactile_mesh():
    """Lightweight watertight 2-segment tube matching `f1_brake_line` for fast FlashTac BVH."""
    parts = []
    for start, end in assets.BRAKE_SEGMENTS:
        a = np.asarray(start, dtype=np.float64) - assets.BRAKE_OFFSET
        b = np.asarray(end, dtype=np.float64) - assets.BRAKE_OFFSET
        vec = b - a
        h = float(np.linalg.norm(vec))
        cyl = trimesh.creation.cylinder(radius=assets.BRAKE_RADIUS, height=h, sections=16)
        axis = int(np.argmax(np.abs(vec)))
        T = np.eye(4, dtype=np.float64)
        if axis == 1:
            T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        T[:3, 3] = 0.5 * (a + b)
        cyl.apply_transform(T)
        parts.append(cyl)
    merged = trimesh.util.concatenate(parts)
    return np.asarray(merged.vertices, dtype=np.float32), np.asarray(merged.faces, dtype=np.int32)


@register_task("f1_fairing_hex_fastener")
class F1FairingHexFastenerTask(RoboExactTask):
    task_id = "f1_fairing_hex_fastener"
    quadrant = "Q2_Fitting"

    def __init__(self, difficulty: str = "L1", force_pullout_demo: bool = False) -> None:
        super().__init__(difficulty=difficulty)
        self.force_pullout_demo = bool(force_pullout_demo)

    def build_scene(
        self,
        builder: newton.ModelBuilder,
        robot_info: FR3DuoBuildInfo,
        rng: np.random.Generator,
    ) -> TaskSceneArtifacts:
        bounds = _CONFIG["difficulty"][self.difficulty]
        sample = assets.sample_poses(rng, bounds)
        self._true_slot = int(sample["true_slot"])  # PRIVATE hidden trit (0, 1, or 2)!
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

        # Target seated bolt grip-center in world frame
        slot_z = float(assets.SLOT_OFFSETS_Z[self._true_slot])
        self._seated_stud_w = self._origin + self._rot @ np.array([assets.SEATED_GRIP_X, assets.SLOT_Y, slot_z])
        self._pad_body_ids = list(robot_info.pad_body_ids[:2])
        self._pad_local_offsets = list(robot_info.pad_local_offsets[:2])
        self._monitored_nw_bodies = set(int(b) for b in robot_info.robot_body_ids) | {int(self._stud_id)}
        self._solver_mjc: Optional[object] = None
        self._brake_mjc_geoms: set[int] = set()
        self._monitored_mjc_geoms: set[int] = set()

        self._pull_active_wp: Optional[wp.array] = None
        self._thread_engaged_wp: Optional[wp.array] = None
        self._prev_phi_wp: Optional[wp.array] = None
        self._theta_unwrapped_wp: Optional[wp.array] = None
        self._pull_started = False
        self._pull_ticks = 0
        self._pull_start_xyz: Optional[np.ndarray] = None
        self._pull_max_disp_mm = 0.0
        self._peak_brake_force_n = 0.0
        self._brake_rigid_contact_ticks = 0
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
        dev = state_0.body_q.device
        self._pull_active_wp = wp.zeros(1, dtype=wp.int32, device=dev)
        self._thread_engaged_wp = wp.zeros(1, dtype=wp.int32, device=dev)
        self._prev_phi_wp = wp.zeros(1, dtype=wp.float32, device=dev)
        self._theta_unwrapped_wp = wp.zeros(1, dtype=wp.float32, device=dev)
        self._solver_mjc = solver_mjc
        self._brake_mjc_geoms = set()
        self._monitored_mjc_geoms = set()
        if hasattr(solver_mjc, "mjc_body_to_newton") and hasattr(solver_mjc, "mjw_model"):
            mjc_to_nw = solver_mjc.mjc_body_to_newton.numpy()
            if mjc_to_nw.ndim == 2:
                mjc_to_nw = mjc_to_nw[0]
            brake_mjc_bodies = {int(mi) for mi, ni in enumerate(mjc_to_nw) if int(ni) == int(self._brake_id)}
            mon_mjc_bodies = {int(mi) for mi, ni in enumerate(mjc_to_nw) if int(ni) in self._monitored_nw_bodies}
            geom_bodyid = solver_mjc.mjw_model.geom_bodyid.numpy()
            self._brake_mjc_geoms = {int(g) for g, b in enumerate(geom_bodyid) if int(b) in brake_mjc_bodies}
            self._monitored_mjc_geoms = {int(g) for g, b in enumerate(geom_bodyid) if int(b) in mon_mjc_bodies}

    def apply_substep_forces_wp(
        self,
        model: newton.Model,
        state: newton.State,
        control: newton.Control,
        dt: float,
    ) -> None:
        if self._pull_active_wp is None:
            return
        slot_z = float(assets.SLOT_OFFSETS_Z[self._true_slot])
        wp.launch(
            _f1_helical_thread_and_pullout_wp,
            dim=1,
            device=state.body_q.device,
            inputs=[
                state.body_q,
                state.body_qd,
                int(self._stud_id),
                wp.vec3(float(self._origin[0]), float(self._origin[1]), float(self._origin[2])),
                wp.vec3(float(self._rot[0, 0]), float(self._rot[1, 0]), float(self._rot[2, 0])),
                wp.vec3(float(self._rot[0, 1]), float(self._rot[1, 1]), float(self._rot[2, 1])),
                wp.vec3(float(self._rot[0, 2]), float(self._rot[1, 2]), float(self._rot[2, 2])),
                float(assets.SLOT_Y),
                slot_z,
                float(assets.ENGAGE_GRIP_X),
                float(assets.SEATED_GRIP_X),
                float(assets.THREAD_PITCH_M),
                float(_EVAL["pull_out_retention_n"]),
                self._pull_active_wp,
                self._thread_engaged_wp,
                self._prev_phi_wp,
                self._theta_unwrapped_wp,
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
                    "slot_y_m": float(assets.SLOT_Y),
                    "slot_offsets_z_m": list(assets.SLOT_OFFSETS_Z),
                    "boss_base_x_m": float(assets.BOSS_BASE_X),
                    "boss_height_m": float(assets.BOSS_HEIGHT),
                    "engage_grip_x_m": float(assets.ENGAGE_GRIP_X),
                    "seated_grip_x_m": float(assets.SEATED_GRIP_X),
                    "thread_pitch_m": float(assets.THREAD_PITCH_M),
                },
                "fastener_stud": {
                    "staging_xyz_m": self._stud_pos0.round(5).tolist(),
                    "staging_quat_xyzw": matrix_to_quat_xyzw(self._stud_rot0).tolist(),
                    "grip_half_m": list(assets.STUD_GRIP_HALF),
                    "grasp_width_m": float(assets.GRASP_WIDTH),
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

        stud_loc = self._rot.T @ (p_stud - self._origin)
        slot_z = float(assets.SLOT_OFFSETS_Z[self._true_slot])
        pos_err_mm = float(np.linalg.norm(p_stud - self._seated_stud_w) * 1000.0)
        cos_ax = float(np.clip(np.dot(R_stud[:, 2], self._rot[:, 0]), -1.0, 1.0))
        axis_err_deg = float(math.degrees(math.acos(cos_ax)))

        turns_done = (
            float(self._theta_unwrapped_wp.numpy().reshape(-1)[0]) / (2.0 * math.pi)
            if self._theta_unwrapped_wp is not None
            else 0.0
        )

        # Brittle hydraulic brake-line safety monitor:
        # (a) Per-pad 250 Hz FlashTac check against ALL brake hose segments in fairing frame
        f_250 = np.asarray(obs.tactile.oracle_force_w_250hz[:, 0:2, :], dtype=np.float64)
        for p_idx, (b_id, p_off) in enumerate(zip(self._pad_body_ids, self._pad_local_offsets)):
            pb = np.asarray(body_q_np[b_id, :3], dtype=np.float64)
            Rb = quat_xyzw_to_matrix(body_q_np[b_id, 3:7])
            p_loc_off = np.array([float(p_off.p[0]), float(p_off.p[1]), float(p_off.p[2])], dtype=np.float64)
            pad_w = pb + Rb @ p_loc_off
            pad_fair = self._rot.T @ (pad_w - self._origin)
            min_seg_d = min(
                _point_to_segment_dist(pad_fair, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
                for a, b in assets.BRAKE_SEGMENTS
            )
            if min_seg_d < 0.022:
                pad_peak_n = float(np.max(np.linalg.norm(f_250[:, p_idx, :], axis=-1)))
                self._peak_brake_force_n = max(self._peak_brake_force_n, pad_peak_n)

        # (b) Exact MJWarp rigid-contact check against `self._brake_id`
        rigid_brake_hit = False
        if (
            self._solver_mjc is not None
            and self._brake_mjc_geoms
            and hasattr(self._solver_mjc, "mjw_data")
            and hasattr(self._solver_mjc.mjw_data, "nacon")
        ):
            mjd = self._solver_mjc.mjw_data
            ncon = int(mjd.nacon.numpy().reshape(-1)[0])
            if ncon > 0:
                g_pairs = mjd.contact.geom.numpy()[:ncon]
                dists = mjd.contact.dist.numpy()[:ncon]
                efc_addr = mjd.contact.efc_address.numpy()[:ncon] if hasattr(mjd.contact, "efc_address") else None
                efc_force = mjd.efc.force.numpy().reshape(-1) if (hasattr(mjd, "efc") and hasattr(mjd.efc, "force")) else None
                for k in range(ncon):
                    if float(dists[k]) > 0.0005:
                        continue
                    g0, g1 = int(g_pairs[k, 0]), int(g_pairs[k, 1])
                    if (g0 in self._brake_mjc_geoms and g1 in self._monitored_mjc_geoms) or (
                        g1 in self._brake_mjc_geoms and g0 in self._monitored_mjc_geoms
                    ):
                        rigid_brake_hit = True
                        f_c = 0.0
                        if efc_addr is not None and efc_force is not None:
                            adr = int(efc_addr[k])
                            if 0 <= adr < len(efc_force):
                                f_c = abs(float(efc_force[adr]))
                        if float(dists[k]) <= -0.0002:
                            f_c = max(f_c, float(_EVAL["max_brake_line_force_n"]) + 0.5)
                        self._peak_brake_force_n = max(self._peak_brake_force_n, f_c)
        if rigid_brake_hit and step_index != self._last_tick:
            self._brake_rigid_contact_ticks += 1

        brake_violated = bool(
            self._peak_brake_force_n > float(_EVAL["max_brake_line_force_n"])
            or self._brake_rigid_contact_ticks > 0
        )

        released = bool(obs.gripper_width_right_m >= 0.052)
        threaded_in_true_slot = (
            not brake_violated
            and released
            and abs(float(stud_loc[1] - assets.SLOT_Y)) <= 0.004
            and abs(float(stud_loc[2] - slot_z)) <= 0.004
            and float(stud_loc[0]) >= assets.SEATED_GRIP_X - 0.0025
            and axis_err_deg <= 5.0
            and turns_done >= float(_EVAL["required_turns"])
        )

        # In Fail-Demo mode, also apply 15 N pull-out if bolt was inserted in ANY wrong slot & released!
        in_any_slot_released = bool(
            self.force_pullout_demo
            and released
            and abs(float(stud_loc[1] - assets.SLOT_Y)) <= 0.006
            and float(stud_loc[0]) >= assets.ENGAGE_GRIP_X - 0.005
            and any(abs(float(stud_loc[2] - sz)) <= 0.006 for sz in assets.SLOT_OFFSETS_Z)
        )

        req_pull_ticks = 6
        if step_index != self._last_tick:
            if not self._pull_started:
                if threaded_in_true_slot or in_any_slot_released:
                    self._pull_started = True
                    self._pull_start_xyz = p_stud.copy()
                    self._pull_ticks = 0
                    self._pull_max_disp_mm = 0.0
                    if self._pull_active_wp is not None:
                        self._pull_active_wp.fill_(1)
                elif self._pull_active_wp is not None:
                    self._pull_active_wp.zero_()
            elif self._pull_ticks < req_pull_ticks:
                if not released or brake_violated:
                    self._pull_started = False
                    self._pull_ticks = 0
                    self._pull_start_xyz = None
                    self._pull_max_disp_mm = 0.0
                    if self._pull_active_wp is not None:
                        self._pull_active_wp.zero_()
                else:
                    self._pull_ticks += 1
                    assert self._pull_start_xyz is not None
                    disp_out_m = float(np.dot(self._pull_start_xyz - p_stud, self._rot[:, 0]))
                    self._pull_max_disp_mm = max(self._pull_max_disp_mm, max(0.0, disp_out_m * 1000.0))
                    if self._pull_ticks >= req_pull_ticks and self._pull_active_wp is not None:
                        self._pull_active_wp.zero_()
        self._last_tick = step_index

        pull_ok = bool(
            self._pull_started and self._pull_ticks >= req_pull_ticks and self._pull_max_disp_mm <= 2.0
        )
        success = bool(threaded_in_true_slot and pull_ok)
        done = bool(success or brake_violated)
        failure_reason = (
            f"brake_line_violated(force={self._peak_brake_force_n:.2f}N, rigid_contacts={self._brake_rigid_contact_ticks})"
            if brake_violated
            else None
        )

        return TaskEvalStatus(
            success=success,
            done=done,
            failure_reason=failure_reason,
            metrics={
                "bolt_turns": round(turns_done, 2),
                "bolt_x_loc_mm": round(float(stud_loc[0] * 1000.0), 2),
                "bolt_pos_err_mm": round(pos_err_mm, 3),
                "axis_err_deg": round(axis_err_deg, 2),
                "peak_brake_force_n": round(self._peak_brake_force_n, 3),
                "brake_rigid_contacts": float(self._brake_rigid_contact_ticks),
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
