"""Seeded Maxwell assembly scene and independent, release-only scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import newton
import numpy as np
import yaml

from ...core.contracts import ObservationPacket, VisibleStateProxy
from ...env.task_registry import register_task
from ...robot.fr3_duo_builder import FR3DuoBuildInfo
from ...robot.kinematics import matrix_to_quat_xyzw, quat_xyzw_to_matrix, rpy_to_matrix
from ..base_task import RoboExactTask, TaskEvalStatus, TaskSceneArtifacts
from . import assets

_CONFIG = yaml.safe_load(Path(__file__).with_name("task.yaml").read_text(encoding="utf-8"))
TABLE_Z = _CONFIG["workspace"]["table_top_z_m"]
_LIMITS = _CONFIG["evaluation"]


@dataclass(frozen=True)
class Layout:
    surface: np.ndarray
    board_rot: np.ndarray
    pickup: np.ndarray
    pickup_rot: np.ndarray

    @property
    def seated(self) -> np.ndarray:
        return self.surface + assets.SEATED_DISC_Z * self.board_rot[:, 2]


def sample_layout(difficulty: str, rng: np.random.Generator) -> Layout:
    """Draw all eight independent offsets without conditioning on the IK solution."""
    bounds = _CONFIG["difficulty"][difficulty]
    nominal = _CONFIG["workspace"]

    def offset(key, count=None):
        return 0.001 * rng.uniform(-bounds[key], bounds[key], size=count)

    def angle(key):
        return np.deg2rad(rng.uniform(-bounds[key], bounds[key]))

    surface = np.array(nominal["board_surface_xyz_m"])
    surface[:2] += offset("board_xy_mm", 2)
    surface[2] += offset("dz_mm")
    board_rot = rpy_to_matrix(angle("tilt_deg"), 0, angle("board_yaw_deg"))
    xy = np.array(nominal["pickup_xy_m"]) + offset("pickup_xy_mm", 2)
    pickup = np.array([*xy, TABLE_Z + assets.R_BALL - assets.PIN_Z])
    pickup_rot = rpy_to_matrix(0, 0, angle("pickup_yaw_deg"))

    # Include the entire underside, not just the downhill edge of the top face.
    sx, sy, sz = assets.BOARD_SIZE
    lowest = surface[2] - np.abs(board_rot[2]) @ [sx / 2, sy / 2, sz]
    if lowest <= TABLE_Z or assets.wall_reactions(board_rot).min() <= 0:
        raise ValueError("Board intersects the table or lacks a six-contact static equilibrium")
    return Layout(surface, board_rot, pickup, pickup_rot)


@register_task("g7_maxwell_mount")
class G7MaxwellMountTask(RoboExactTask):
    task_id = "g7_maxwell_mount"
    quadrant = "Q1_Geometry"

    def build_scene(
        self,
        builder: newton.ModelBuilder,
        robot_info: FR3DuoBuildInfo,
        rng: np.random.Generator,
    ) -> TaskSceneArtifacts:
        self.layout = layout = sample_layout(self.difficulty, rng)
        board, board_mesh, board_vis = assets.add_breadboard(
            builder, layout.surface, layout.board_rot, TABLE_Z
        )
        mount, mount_mesh, mount_vis = assets.add_mount(builder, layout.pickup, layout.pickup_rot)
        self.mount_id = mount
        self.peak_preload_n = 0.0
        self.post_release_hold_ticks = 0
        self._last_tick = None
        return TaskSceneArtifacts(
            tactile_body_meshes={mount: mount_mesh, board: board_mesh},
            pad_candidate_bodies=[[mount, board] for _ in robot_info.pad_body_ids],
            visual_shapes=board_vis + mount_vis,
            tracked_body_ids=[mount],
            task_handles={"mount_body_id": mount, "board_body_id": board},
        )

    def get_visible_state_proxy(self, body_q_np: np.ndarray) -> VisibleStateProxy:
        # A staging observation, never a stream of ground-truth poses inside the grasp.
        layout = self.layout
        yaw = np.arctan2(layout.pickup_rot[1, 0], layout.pickup_rot[0, 0])
        board = layout.board_rot
        sx, sy, thickness = assets.BOARD_SIZE
        rise = assets.GROOVE_RISE
        center = layout.surface + board[:, 2] * ((rise - thickness) / 2)
        return VisibleStateProxy(
            task_id=self.task_id,
            difficulty=self.difficulty,
            visible_objects={
                "mount": {
                    "staging_xyz_m": layout.pickup.round(4).tolist(),
                    "staging_yaw_deg": round(float(np.rad2deg(yaw)), 1),
                    "stem_half_m": list(assets.STEM_HALF),
                },
                "breadboard": {
                    "surface_xyz_m": layout.surface.tolist(),
                    "quat_xyzw": matrix_to_quat_xyzw(board).tolist(),
                    "index_direction_w": board[:, 0].tolist(),
                    "box_center_w": center.tolist(),
                    "box_size_xyz_m": [sx, sy, thickness + rise],
                },
                "table": {"top_z_m": TABLE_Z},
            },
            workspace_bounds_xyz=((-0.20, 0.90), (-0.70, 0.70), (TABLE_Z, 1.60)),
        )

    def evaluate(
        self,
        body_q_np: np.ndarray,
        body_qd_np: np.ndarray,
        obs: ObservationPacket,
        step_index: int,
    ) -> TaskEvalStatus:
        layout = self.layout
        pose = np.asarray(body_q_np[self.mount_id], dtype=np.float64)
        rotation = quat_xyzw_to_matrix(pose[3:7])
        pos_err = float(1000 * np.linalg.norm(pose[:3] - layout.seated))
        relative = layout.board_rot.T @ rotation
        rot_err = float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
        pins = pose[:3] + assets.PIN_CENTERS @ rotation.T
        targets = layout.surface + assets.PIN_TARGETS @ layout.board_rot.T
        pin_err = float(1000 * np.linalg.norm(pins - targets, axis=1).max())
        speed = float(np.linalg.norm(body_qd_np[self.mount_id, :3]))

        if pos_err < _LIMITS["preload_range_mm"]:
            # Reaction ON the pads is positive along +n when pushing down. Sum
            # before projection so opposing pinch forces cancel. Hanging weight
            # contributes a negative projection and cannot earn preload credit.
            forces = obs.tactile.oracle_force_w_25hz[2:4]
            preload = float(forces.sum(axis=0) @ layout.board_rot[:, 2])
            self.peak_preload_n = max(self.peak_preload_n, preload)

        stable = (
            obs.gripper_width_right_m >= _LIMITS["release_gap_m"]
            and pos_err <= _LIMITS["pos_err_mm"]
            and rot_err <= _LIMITS["rot_err_deg"]
            and pin_err <= _LIMITS["max_pin_err_mm"]
            and speed < _LIMITS["speed_m_s"]
        )
        if not stable:
            self.post_release_hold_ticks = 0
        elif step_index != self._last_tick:
            consecutive = self._last_tick is not None and step_index == self._last_tick + 1
            self.post_release_hold_ticks = self.post_release_hold_ticks + 1 if consecutive else 1
        self._last_tick = step_index
        success = (
            self.post_release_hold_ticks >= _LIMITS["post_release_hold_ticks"]
            and self.peak_preload_n >= _LIMITS["min_preload_n"]
        )
        return TaskEvalStatus(
            success=success,
            done=success,
            metrics={
                "pos_err_mm": pos_err,
                "rot_err_deg": rot_err,
                "max_pin_err_mm": pin_err,
                "linear_speed_m_s": speed,
                "peak_preload_n": self.peak_preload_n,
                "post_release_hold_ticks": float(self.post_release_hold_ticks),
            },
        )

    def get_usd_assets(
        self,
        body_q_np: np.ndarray,
        task_handles: dict[str, object],
    ) -> list[dict[str, object]]:
        usd_dir = Path(__file__).resolve().parents[3] / "assets" / "usd"
        board_id = int(task_handles["board_body_id"])
        mount_id = int(task_handles["mount_body_id"])
        bx, by, bz = [float(v) for v in body_q_np[board_id, :3]]
        board_rot = quat_xyzw_to_matrix(body_q_np[board_id, 3:7])
        # Exact mid-slab termination: at bz - 0.5*thickness/cos(tilt), even at 25 deg tilt the 12.5 mm shaft
        # is >=3.0 mm inside the uphill underside (zero air gap) AND >=3.0 mm below the downhill top face (zero poke-through)!
        thickness = float(assets.BOARD_SIZE[2])
        cos_t = max(float(board_rot[2, 2]), 0.5)
        shaft_top_z = bz - 0.5 * thickness / cos_t
        shaft_height = max(0.020, shaft_top_z - float(TABLE_Z))
        return [
            {
                "name": "g7_breadboard",
                "usd_path": str(usd_dir / "g7_breadboard.usd"),
                "body_id": board_id,
            },
            {
                "name": "g7_optical_post_base",
                "usd_path": str(usd_dir / "g7_optical_post_base.usd"),
                "body_id": -1,
                "fixed_pos_w": (bx, by, float(TABLE_Z)),
                "fixed_quat_xyzw": (0.0, 0.0, 0.0, 1.0),
            },
            {
                "name": "g7_optical_post_shaft",
                "usd_path": str(usd_dir / "g7_optical_post_shaft.usd"),
                "body_id": -1,
                "fixed_pos_w": (bx, by, float(TABLE_Z)),
                "fixed_quat_xyzw": (0.0, 0.0, 0.0, 1.0),
                "fixed_scale_xyz": (1.0, 1.0, float(shaft_height)),
            },
            {
                "name": "g7_mirror_mount",
                "usd_path": str(usd_dir / "g7_mirror_mount.usd"),
                "body_id": mount_id,
            },
        ]

    def make_expert(self, planners=None, use_curobo: bool = True):
        from .expert_controller import G7MaxwellExpertController

        rp = planners.get("right") if isinstance(planners, dict) else None
        return G7MaxwellExpertController(planner=rp, use_curobo=use_curobo)
