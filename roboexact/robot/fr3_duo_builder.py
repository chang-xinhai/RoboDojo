"""Authoritative Stationary FR3 Duo + Franka Hand + Panda-Adapter-GS-Mini + GelSight Mini + 2x D405 Builder.

Constructs a single source-of-truth NVIDIA Newton 1.6.1 articulated model (`SolverMuJoCo / MJWarp`)
where:
  - Both 7-DoF FR3v2.1 arms use exact official `fr3_duo_mount_v0_3` shoulder poses and FR3v2.1 kinematics.
  - Both hands use official `franka_hand` coupled 80 mm prismatic stroke (`0..40 mm` per finger).
  - Each finger mounts the real `Panda-Adapter-GS-Mini` + `GelSight Mini` housing (`32x31x28 mm`) +
    `4.25 mm` elastomer (`25.25x20.75x4.25 mm`, `18.6x14.3 mm` optical FOV).
  - Each hand mounts a real physical `42x42x23 mm` Intel RealSense D405 collision body.
  - ZERO DOUBLE-COUNTING INVARIANT: The 4 GelSight Mini elastomer pad regions have MJWarp rigid
    shape collision disabled against grasped/probed workpieces (`has_shape_collision=False` on gel
    boxes), so `FlashTac` owns 100% of elastomer-workpiece contact and scatters equal-and-opposite
    reaction wrenches to `state.body_f` for both finger links and rigid workpieces!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import warp as wp
import newton

from .kinematics import (
    FR3DuoMountSpec,
    FR3V2_EFFORT_LIMIT,
    FR3V2_HAND_RPY,
    FR3V2_JOINT8_XYZ,
    FR3V2_JOINTS,
    FR3V2_Q_LOWER,
    FR3V2_Q_UPPER,
    matrix_to_quat_xyzw,
    rpy_to_matrix,
)


def _wp_quat_from_rpy(roll: float, pitch: float, yaw: float) -> wp.quat:
    q = matrix_to_quat_xyzw(rpy_to_matrix(roll, pitch, yaw))
    return wp.quat(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _wp_quat_from_basis(ex: np.ndarray, ey: np.ndarray, ez: np.ndarray) -> wp.quat:
    R = np.column_stack([ex, ey, ez]).astype(np.float64)
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-5, "Pad basis must be right-handed SO(3)"
    q = matrix_to_quat_xyzw(R)
    return wp.quat(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


# Pad local frame inside Franka finger link:
# Franka finger1 moves along +Y_hand (leftfinger, +Y side), finger2 moves along -Y_hand (rightfinger, -Y side).
# GelSight Mini active surface faces INWARD toward the gripper centerline (Y=0):
#   - finger1 (+Y side): outward gel normal (+Z_pad) points toward -Y_hand;
#                        pad +X (25.25 mm length) along +Z_hand; pad +Y (20.75 mm width) along -X_hand.
#   - finger2 (-Y side): outward gel normal (+Z_pad) points toward +Y_hand;
#                        pad +X (25.25 mm length) along +Z_hand; pad +Y (20.75 mm width) along +X_hand.
Q_PAD_FINGER1_NEG_Y = _wp_quat_from_basis(
    np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])
)
Q_PAD_FINGER2_POS_Y = _wp_quat_from_basis(
    np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
)


@dataclass(frozen=True)
class HardwareDimensions:
    """Single source-of-truth physical dimensions for the assembled FR3 Duo + GelSight Mini rig."""

    # Franka Hand carriage & stroke
    carriage_z_m: float = 0.0584
    palm_bottom_z_m: float = 0.0684
    stroke_per_finger_m: float = 0.040          # 0..40 mm -> 80 mm coupled stroke

    # Panda-Adapter-GS-Mini + GelSight Mini stack
    # Official GelSight Mini body: 32 mm (X) x 28 mm (Y, jaw axis) x 31 mm (Z)
    # Official elastomer: 25.25 mm (along Z) x 20.75 mm (along X) x 4.25 mm (along Y)
    housing_size_x_m: float = 0.032
    housing_depth_y_m: float = 0.028
    housing_size_z_m: float = 0.031
    adapter_overhang_y_m: float = 0.002         # 2 mm adapter backplate -> 28 + 2 = 30 mm per side -> W_outer = g + 60 mm!
    elastomer_len_z_m: float = 0.02525
    elastomer_wid_x_m: float = 0.02075
    elastomer_thick_y_m: float = 0.00425
    optical_fov_z_m: float = 0.0186
    optical_fov_x_m: float = 0.0143

    # Axial placement in hand frame (from carriage z=0.0584 down to TCP pad center z=0.1304)
    # Adapter neck bridges z in [0.0584, 0.1149] (56.5 mm); GelSight Mini sits at z_center = 0.1304 (spans [0.1149, 0.1459])
    pad_center_z_in_hand_m: float = 0.1304
    # At q_finger = 0.0, inner gel surface sits at |y| = gel_inner_zero_y_m so g_min = 2 * gel_inner_zero_y_m.
    # With Franka carriage inner saddle + adapter offset = 4.0 mm per side -> g_min = 8.0 mm, g_max = 88.0 mm!
    gel_inner_zero_y_m: float = 0.004

    # RealSense D405 wrist chassis (42 x 42 x 23 mm) mounted on +X face of Franka Hand, pitched -25.2 deg inward toward TCP!
    d405_size_xyz_m: Tuple[float, float, float] = (0.042, 0.042, 0.023)
    d405_mount_xyz_m: Tuple[float, float, float] = (0.052, 0.0, 0.032)
    d405_mount_rpy_rad: Tuple[float, float, float] = (0.0, -0.44, 0.0)

    @property
    def g_min_m(self) -> float:
        return 2.0 * self.gel_inner_zero_y_m

    @property
    def g_max_m(self) -> float:
        return 2.0 * (self.gel_inner_zero_y_m + self.stroke_per_finger_m)

    @property
    def pad_tip_z_in_hand_m(self) -> float:
        return self.pad_center_z_in_hand_m + 0.5 * self.housing_size_z_m

    @property
    def d_throat_m(self) -> float:
        """Usable throat depth from GelSight Mini distal tip back to Franka Hand palm face."""
        return self.pad_tip_z_in_hand_m - self.palm_bottom_z_m

    @property
    def pad_center_throat_m(self) -> float:
        """Depth from GelSight Mini optical center back to Franka Hand palm face."""
        return self.pad_center_z_in_hand_m - self.palm_bottom_z_m

    def outer_jaw_width_m(self, gap_m: float) -> float:
        """Exact outer envelope W_outer(g) = g + 2 * (housing_depth_y + adapter_overhang_y) = g + 60 mm."""
        return float(gap_m) + 2.0 * (self.housing_depth_y_m + self.adapter_overhang_y_m)

    def finger_q_for_gap(self, gap_m: float) -> float:
        clamped = min(max(float(gap_m), self.g_min_m), self.g_max_m)
        return 0.5 * (clamped - self.g_min_m)

    def gap_for_finger_q(self, q_f1: float, q_f2: float) -> float:
        return self.g_min_m + float(q_f1) + float(q_f2)


@dataclass
class FR3DuoBuildInfo:
    """Indices and metadata returned after adding FR3 Duo to a `newton.ModelBuilder`."""

    mount_spec: FR3DuoMountSpec
    dims: HardwareDimensions
    left_arm_joint_ids: List[int]
    right_arm_joint_ids: List[int]
    left_finger_joint_ids: List[int]
    right_finger_joint_ids: List[int]
    left_hand_body_id: int
    right_hand_body_id: int
    left_finger_body_ids: Tuple[int, int]   # (finger1 +Y, finger2 -Y)
    right_finger_body_ids: Tuple[int, int]  # (finger1 +Y, finger2 -Y)
    head_camera_body_id: int
    # Ordered 4 tactile pads: [L_finger1, L_finger2, R_finger1, R_finger2]
    pad_body_ids: List[int]
    pad_local_offsets: List[wp.transform]
    # Joint coordinate indices inside `joint_q` / `joint_target_q`
    left_arm_q_slice: slice
    left_finger_q_slice: slice
    right_arm_q_slice: slice
    right_finger_q_slice: slice
    robot_body_ids: List[int]
    visual_shapes: List[Dict[str, object]] = field(default_factory=list)


# Comfortable bimanual neutral ready poses (tested collision-free above z=0.75 m table)
DEFAULT_HOME_Q_LEFT = np.array([0.10, -0.35, -0.25, -2.05, 0.15, 1.85, 0.65], dtype=np.float64)
DEFAULT_HOME_Q_RIGHT = np.array([-0.10, -0.35, 0.25, -2.05, -0.15, 1.85, 0.90], dtype=np.float64)


def _add_fr3_arm_and_hand(
    builder: newton.ModelBuilder,
    side: str,
    parent_body: int,
    shoulder_xyz: Tuple[float, float, float],
    shoulder_rpy: Tuple[float, float, float],
    dims: HardwareDimensions,
    home_q: np.ndarray,
    init_gap_m: float,
    enable_housing_collision: bool = True,
    arm_kp: Tuple[float, ...] = (4500.0, 4500.0, 4000.0, 4000.0, 1600.0, 1400.0, 1000.0),
    arm_kd: Tuple[float, ...] = (220.0, 220.0, 200.0, 200.0, 85.0, 75.0, 55.0),
    finger_kp: float = 8000.0,
    finger_kd: float = 160.0,
) -> Dict[str, object]:
    """Attach one official 7-DoF FR3v2.1 arm + Franka Hand + Panda-Adapter-GS-Mini + 2x GelSight Mini + D405."""
    # Link masses & approximate link cylinder radii/lengths matching FR3v2.1 physical envelope
    link_masses = [3.0, 3.0, 2.8, 2.8, 2.1, 1.6, 0.8]
    link_vis = [
        (0.055, 0.14),
        (0.055, 0.14),
        (0.050, 0.15),
        (0.050, 0.15),
        (0.045, 0.17),
        (0.042, 0.10),
        (0.038, 0.08),
    ]
    arm_shape_cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0,
        mu=0.5,
        has_shape_collision=False,  # Self-collision avoided by cuRoboV2-Fast; keeps MJWarp contact budget clean
        has_particle_collision=False,
    )
    housing_shape_cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0,
        mu=0.5,
        has_shape_collision=enable_housing_collision,
        has_particle_collision=False,
    )
    # CRITICAL ZERO DOUBLE-COUNTING: GelSight Mini elastomer collision is owned 100% by FlashTac!
    gel_visual_only_cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0,
        mu=0.65,
        has_shape_collision=False,
        has_particle_collision=False,
    )

    body_ids: List[int] = []
    joint_ids: List[int] = []
    visual_shapes: List[Dict[str, object]] = []

    # Link0 fixed at official slanted shoulder mount
    link0 = builder.add_link(
        mass=3.0,
        inertia=wp.mat33(0.012, 0.0, 0.0, 0.0, 0.012, 0.0, 0.0, 0.0, 0.010),
    )
    builder.add_shape_cylinder(link0, radius=0.060, half_height=0.08, cfg=arm_shape_cfg)
    j0_fix = builder.add_joint_fixed(
        parent=parent_body,
        child=link0,
        parent_xform=wp.transform(wp.vec3(*shoulder_xyz), _wp_quat_from_rpy(*shoulder_rpy)),
    )
    body_ids.append(link0)
    joint_ids.append(j0_fix)
    visual_shapes.append({"body": link0, "kind": "cylinder", "radius": 0.060, "half_height": 0.08, "color": (0.92, 0.92, 0.93)})

    prev = link0
    arm_rev_joints: List[int] = []
    for idx, (j_xyz, j_rpy) in enumerate(FR3V2_JOINTS):
        m = link_masses[idx]
        rad, hh = link_vis[idx]
        I_val = max(0.002, 0.25 * m * (rad * rad + hh * hh))
        lnk = builder.add_link(
            mass=m,
            inertia=wp.mat33(I_val, 0.0, 0.0, 0.0, I_val, 0.0, 0.0, 0.0, I_val * 0.7),
        )
        builder.add_shape_capsule(lnk, radius=rad, half_height=hh * 0.65, cfg=arm_shape_cfg)
        j_rev = builder.add_joint_revolute(
            parent=prev,
            child=lnk,
            parent_xform=wp.transform(wp.vec3(*j_xyz), _wp_quat_from_rpy(*j_rpy)),
            axis=wp.vec3(0.0, 0.0, 1.0),
            target_ke=float(arm_kp[idx]),
            target_kd=float(arm_kd[idx]),
            limit_lower=float(FR3V2_Q_LOWER[idx]),
            limit_upper=float(FR3V2_Q_UPPER[idx]),
            effort_limit=float(FR3V2_EFFORT_LIMIT[idx]),
            armature=0.15 if idx < 4 else 0.05,
        )
        body_ids.append(lnk)
        joint_ids.append(j_rev)
        arm_rev_joints.append(j_rev)
        visual_shapes.append({"body": lnk, "kind": "capsule", "radius": rad, "half_height": hh * 0.65, "color": (0.94, 0.94, 0.95) if idx % 2 == 0 else (0.18, 0.20, 0.23)})
        prev = lnk

    # Official Franka Hand attached to link7 via joint8 (z=0.107) + hand_joint (rpy=(0,0,-pi/4))
    hand_body = builder.add_link(
        mass=0.6544 + 0.060,  # Franka Hand + RealSense D405 (60 g)
        inertia=wp.mat33(0.0021, 0.0, 0.0, 0.0, 0.0005, 0.0, 0.0, 0.0, 0.0019),
    )
    # Franka Hand palm box (209 x 44 x 60 mm approximate housing centered at z=0.034 m)
    builder.add_shape_box(
        hand_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.034), wp.quat_identity()),
        hx=0.022,
        hy=0.095,
        hz=0.034,
        cfg=housing_shape_cfg,
    )
    # Physical Intel RealSense D405 collision box (42 x 42 x 23 mm) positioned behind the optical front glass (-13 mm along cam +Z)!
    R_d405 = rpy_to_matrix(*dims.d405_mount_rpy_rad)
    d405_body_center = np.asarray(dims.d405_mount_xyz_m, dtype=np.float64) - R_d405 @ np.array([0.0, 0.0, 0.013])
    d405_xform = wp.transform(wp.vec3(*d405_body_center.tolist()), _wp_quat_from_rpy(*dims.d405_mount_rpy_rad))
    builder.add_shape_box(
        hand_body,
        xform=d405_xform,
        hx=dims.d405_size_xyz_m[0] * 0.5,
        hy=dims.d405_size_xyz_m[1] * 0.5,
        hz=dims.d405_size_xyz_m[2] * 0.5,
        cfg=housing_shape_cfg,
    )
    j_hand = builder.add_joint_fixed(
        parent=prev,
        child=hand_body,
        parent_xform=wp.transform(wp.vec3(*FR3V2_JOINT8_XYZ), _wp_quat_from_rpy(*FR3V2_HAND_RPY)),
    )
    body_ids.append(hand_body)
    joint_ids.append(j_hand)
    visual_shapes.append({"body": hand_body, "kind": "box", "local_xyz": (0.0, 0.0, 0.034), "half": (0.022, 0.095, 0.034), "color": (0.93, 0.93, 0.95)})
    visual_shapes.append({"body": hand_body, "kind": "box", "local_xyz": tuple(d405_body_center.tolist()), "local_rpy": dims.d405_mount_rpy_rad, "half": (dims.d405_size_xyz_m[0] * 0.5, dims.d405_size_xyz_m[1] * 0.5, dims.d405_size_xyz_m[2] * 0.5), "color": (0.14, 0.16, 0.20)})

    # Two opposing prismatic fingers carrying Panda-Adapter-GS-Mini + GelSight Mini
    # Commercial GelSight Mini total thickness = 28 mm (includes 4.25 mm gel -> 23.75 mm rigid shell behind gel)
    # plus 2.0 mm Panda-Adapter backplate = 25.75 mm rigid backing -> 25.75 + 4.25 = 30.0 mm/side -> W_outer = g + 60.0 mm!
    finger_body_ids: List[int] = []
    finger_joint_ids: List[int] = []
    pad_offsets: List[wp.transform] = []
    z_rel_pad = dims.pad_center_z_in_hand_m - dims.carriage_z_m  # 0.1304 - 0.0584 = 0.072 m
    y_gel_surf_mag = dims.gel_inner_zero_y_m                      # 0.004 m at q_finger=0
    rigid_backing_depth_y = (dims.housing_depth_y_m + dims.adapter_overhang_y_m) - dims.elastomer_thick_y_m  # 0.02575 m
    y_housing_center_mag = y_gel_surf_mag + dims.elastomer_thick_y_m + 0.5 * rigid_backing_depth_y
    z_neck_start = max(0.0, dims.palm_bottom_z_m - dims.carriage_z_m)  # 0.010 m (cleanly below palm face!)

    for f_idx, (sign_y, axis_y, q_pad) in enumerate(
        (
            (+1.0, wp.vec3(0.0, 1.0, 0.0), Q_PAD_FINGER1_NEG_Y),   # finger1 (+Y side, moves +Y)
            (-1.0, wp.vec3(0.0, -1.0, 0.0), Q_PAD_FINGER2_POS_Y),  # finger2 (-Y side, moves -Y)
        )
    ):
        f_body = builder.add_link(
            mass=0.0291 + 0.035 + 0.045,  # finger carriage + Panda-Adapter-GS-Mini + GelSight Mini
            inertia=wp.mat33(6e-5, 0.0, 0.0, 0.0, 6e-5, 0.0, 0.0, 0.0, 3e-5),
        )
        # Rigid backing + adapter neck (OUTSIDE elastomer zone so never double-counts pad face!)
        # 1. Adapter neck from palm bottom z_neck_start to z_rel_pad - 0.0155
        z_neck_end = z_rel_pad - 0.5 * dims.housing_size_z_m
        neck_len = z_neck_end - z_neck_start
        z_neck_mid = 0.5 * (z_neck_start + z_neck_end)
        builder.add_shape_box(
            f_body,
            xform=wp.transform(wp.vec3(0.0, sign_y * y_housing_center_mag, z_neck_mid), wp.quat_identity()),
            hx=0.015,
            hy=0.5 * rigid_backing_depth_y,
            hz=0.5 * neck_len,
            cfg=housing_shape_cfg,
        )
        # 2. GelSight Mini rigid enclosure + adapter backplate behind the 4.25 mm elastomer (total outer = g + 60.0 mm!)
        builder.add_shape_box(
            f_body,
            xform=wp.transform(wp.vec3(0.0, sign_y * y_housing_center_mag, z_rel_pad), wp.quat_identity()),
            hx=0.5 * dims.housing_size_x_m,
            hy=0.5 * rigid_backing_depth_y,
            hz=0.5 * dims.housing_size_z_m,
            cfg=housing_shape_cfg,
        )
        # 3. GelSight Mini 4.25 mm elastomer (VISUAL ONLY in MJWarp -> 100% contact owned by FlashTac!)
        y_gel_center = sign_y * (y_gel_surf_mag + 0.5 * dims.elastomer_thick_y_m)
        builder.add_shape_box(
            f_body,
            xform=wp.transform(wp.vec3(0.0, y_gel_center, z_rel_pad), wp.quat_identity()),
            hx=0.5 * dims.elastomer_wid_x_m,
            hy=0.5 * dims.elastomer_thick_y_m,
            hz=0.5 * dims.elastomer_len_z_m,
            cfg=gel_visual_only_cfg,
        )
        j_f = builder.add_joint_prismatic(
            parent=hand_body,
            child=f_body,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, dims.carriage_z_m), wp.quat_identity()),
            axis=axis_y,
            target_ke=finger_kp,
            target_kd=finger_kd,
            limit_lower=0.0,
            limit_upper=dims.stroke_per_finger_m,
            effort_limit=70.0,
            armature=0.02,
        )
        body_ids.append(f_body)
        joint_ids.append(j_f)
        finger_body_ids.append(f_body)
        finger_joint_ids.append(j_f)
        # FlashTac pad frame sits on the OUTER (free contact) elastomer face at y = sign_y * y_gel_surf_mag!
        pad_offsets.append(wp.transform(wp.vec3(0.0, sign_y * y_gel_surf_mag, z_rel_pad), q_pad))

        visual_shapes.append({"body": f_body, "kind": "box", "local_xyz": (0.0, sign_y * y_housing_center_mag, z_neck_mid), "half": (0.015, 0.5 * rigid_backing_depth_y, 0.5 * neck_len), "color": (0.24, 0.27, 0.31)})
        visual_shapes.append({"body": f_body, "kind": "box", "local_xyz": (0.0, sign_y * y_housing_center_mag, z_rel_pad), "half": (0.5 * dims.housing_size_x_m, 0.5 * rigid_backing_depth_y, 0.5 * dims.housing_size_z_m), "color": (0.12, 0.13, 0.16)})
        visual_shapes.append({"body": f_body, "kind": "box", "local_xyz": (0.0, y_gel_center, z_rel_pad), "half": (0.5 * dims.elastomer_wid_x_m, 0.5 * dims.elastomer_thick_y_m, 0.5 * dims.elastomer_len_z_m), "color": (0.38, 0.72, 0.90)})

    return {
        "body_ids": body_ids,
        "joint_ids": joint_ids,
        "arm_rev_joints": arm_rev_joints,
        "finger_joint_ids": finger_joint_ids,
        "hand_body_id": hand_body,
        "finger_body_ids": tuple(finger_body_ids),
        "pad_offsets": pad_offsets,
        "visual_shapes": visual_shapes,
        "home_q": np.asarray(home_q, dtype=np.float64),
        "init_finger_q": dims.finger_q_for_gap(init_gap_m),
    }


def add_fr3_duo_to_builder(
    builder: newton.ModelBuilder,
    mount_spec: Optional[FR3DuoMountSpec] = None,
    dims: Optional[HardwareDimensions] = None,
    home_q_left: Optional[np.ndarray] = None,
    home_q_right: Optional[np.ndarray] = None,
    init_gap_left_m: float = 0.068,
    init_gap_right_m: float = 0.068,
    enable_housing_collision: bool = True,
) -> FR3DuoBuildInfo:
    """Add complete stationary FR3 Duo + Franka Hand + GelSight Mini + D405 + Head D435i to `builder`."""
    mount_spec = mount_spec or FR3DuoMountSpec()
    dims = dims or HardwareDimensions()
    q_l = DEFAULT_HOME_Q_LEFT if home_q_left is None else np.asarray(home_q_left, dtype=np.float64)
    q_r = DEFAULT_HOME_Q_RIGHT if home_q_right is None else np.asarray(home_q_right, dtype=np.float64)

    q_start_before = len(builder.joint_q)
    torso_shape_cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0,
        mu=0.5,
        has_shape_collision=False,
        has_particle_collision=False,
    )

    # Stationary FR3 Duo pedestal + slanted mount torso
    torso_body = builder.add_link(
        mass=25.0,
        inertia=wp.mat33(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.4),
    )
    builder.add_shape_box(
        torso_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.15), wp.quat_identity()),
        hx=0.09,
        hy=0.11,
        hz=0.22,
        cfg=torso_shape_cfg,
    )
    j_base = builder.add_joint_fixed(
        parent=-1,
        child=torso_body,
        parent_xform=wp.transform(
            wp.vec3(*mount_spec.base_world_xyz),
            _wp_quat_from_rpy(*mount_spec.base_world_rpy),
        ),
    )

    # Head mast + RealSense D435i housing positioned behind optical glass (-16 mm along -X so rays never self-occlude!)
    head_body = builder.add_link(
        mass=1.2,
        inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01),
    )
    builder.add_shape_box(
        head_body,
        xform=wp.transform(wp.vec3(-0.016, 0.0, 0.0), wp.quat_identity()),
        hx=0.0125,
        hy=0.045,
        hz=0.0125,
        cfg=torso_shape_cfg,
    )
    head_rel_xyz = (
        mount_spec.head_link_xyz[0] + mount_spec.head_cam_xyz[0],
        mount_spec.head_link_xyz[1] + mount_spec.head_cam_xyz[1],
        mount_spec.head_link_xyz[2] + mount_spec.head_cam_xyz[2],
    )
    j_head = builder.add_joint_fixed(
        parent=torso_body,
        child=head_body,
        parent_xform=wp.transform(wp.vec3(*head_rel_xyz), _wp_quat_from_rpy(*mount_spec.head_cam_rpy)),
    )

    # Mount origin offset into left/right shoulder transforms
    ox, oy, oz = mount_spec.mount_origin_xyz
    left_sh_xyz = (
        ox + mount_spec.left_shoulder_xyz[0],
        oy + mount_spec.left_shoulder_xyz[1],
        oz + mount_spec.left_shoulder_xyz[2],
    )
    right_sh_xyz = (
        ox + mount_spec.right_shoulder_xyz[0],
        oy + mount_spec.right_shoulder_xyz[1],
        oz + mount_spec.right_shoulder_xyz[2],
    )

    left = _add_fr3_arm_and_hand(
        builder,
        "left",
        torso_body,
        left_sh_xyz,
        mount_spec.left_shoulder_rpy,
        dims,
        q_l,
        init_gap_left_m,
        enable_housing_collision=enable_housing_collision,
    )
    right = _add_fr3_arm_and_hand(
        builder,
        "right",
        torso_body,
        right_sh_xyz,
        mount_spec.right_shoulder_rpy,
        dims,
        q_r,
        init_gap_right_m,
        enable_housing_collision=enable_housing_collision,
    )

    all_joints = [j_base, j_head] + left["joint_ids"] + right["joint_ids"]
    builder.add_articulation(all_joints)

    # Assign initial joint_q: [left_arm(7), left_fingers(2), right_arm(7), right_fingers(2)] = 18 DOFs
    left_arm_sl = slice(q_start_before + 0, q_start_before + 7)
    left_fin_sl = slice(q_start_before + 7, q_start_before + 9)
    right_arm_sl = slice(q_start_before + 9, q_start_before + 16)
    right_fin_sl = slice(q_start_before + 16, q_start_before + 18)

    for i in range(7):
        builder.joint_q[left_arm_sl.start + i] = float(q_l[i])
        builder.joint_q[right_arm_sl.start + i] = float(q_r[i])
    builder.joint_q[left_fin_sl.start + 0] = float(left["init_finger_q"])
    builder.joint_q[left_fin_sl.start + 1] = float(left["init_finger_q"])
    builder.joint_q[right_fin_sl.start + 0] = float(right["init_finger_q"])
    builder.joint_q[right_fin_sl.start + 1] = float(right["init_finger_q"])

    visual_shapes = [
        {"body": torso_body, "kind": "box", "local_xyz": (0.0, 0.0, -0.15), "half": (0.09, 0.11, 0.22), "color": (0.20, 0.22, 0.26)},
        {"body": head_body, "kind": "box", "local_xyz": (-0.016, 0.0, 0.0), "half": (0.0125, 0.045, 0.0125), "color": (0.14, 0.16, 0.19)},
    ] + left["visual_shapes"] + right["visual_shapes"]

    return FR3DuoBuildInfo(
        mount_spec=mount_spec,
        dims=dims,
        left_arm_joint_ids=left["arm_rev_joints"],
        right_arm_joint_ids=right["arm_rev_joints"],
        left_finger_joint_ids=left["finger_joint_ids"],
        right_finger_joint_ids=right["finger_joint_ids"],
        left_hand_body_id=left["hand_body_id"],
        right_hand_body_id=right["hand_body_id"],
        left_finger_body_ids=left["finger_body_ids"],
        right_finger_body_ids=right["finger_body_ids"],
        head_camera_body_id=head_body,
        pad_body_ids=list(left["finger_body_ids"]) + list(right["finger_body_ids"]),
        pad_local_offsets=list(left["pad_offsets"]) + list(right["pad_offsets"]),
        left_arm_q_slice=left_arm_sl,
        left_finger_q_slice=left_fin_sl,
        right_arm_q_slice=right_arm_sl,
        right_finger_q_slice=right_fin_sl,
        robot_body_ids=[torso_body, head_body] + left["body_ids"] + right["body_ids"],
        visual_shapes=visual_shapes,
    )
