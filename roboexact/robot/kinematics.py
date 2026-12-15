"""Official Franka FR3 Duo kinematics, transforms, and 1 kHz joint torque vs wrist wrench separation.

All link offsets, slanted shoulder angles ([±51.185°, -10.002°, ±26.548°]), joint limits,
and head camera mounting frames come directly from `frankarobotics/franka_description@2.9.0`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Extrinsic XYZ (URDF roll-pitch-yaw) rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 right-handed rotation matrix to unit quaternion [qx, qy, qz, qw]."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    return q


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
    qx, qy, qz, qw = [float(v) for v in q]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def make_transform(xyz: Tuple[float, float, float], rpy: Tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_matrix(*rpy)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ p
    return inv


# Official FR3v2.1 joint kinematic table from franka_description/robots/fr3v2_1/kinematics.yaml
FR3V2_JOINTS: Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], ...] = (
    ((0.0, 0.0, 0.333), (0.0, 0.0, 0.0)),                      # joint1
    ((0.0, 0.0, 0.0), (-math.pi * 0.5, 0.0, 0.0)),             # joint2
    ((0.0, -0.316, 0.0), (math.pi * 0.5, 0.0, 0.0)),           # joint3
    ((0.0825, 0.0, 0.0), (math.pi * 0.5, 0.0, 0.0)),           # joint4
    ((-0.0825, 0.384, 0.0), (-math.pi * 0.5, 0.0, 0.0)),       # joint5
    ((0.0, 0.0, 0.0), (math.pi * 0.5, 0.0, 0.0)),              # joint6
    ((0.088, 0.0, 0.0), (math.pi * 0.5, 0.0, 0.0)),            # joint7
)
FR3V2_JOINT8_XYZ = (0.0, 0.0, 0.107)
FR3V2_HAND_RPY = (0.0, 0.0, -math.pi * 0.25)

FR3V2_Q_LOWER = np.array([-2.90074, -1.83609, -2.90074, -3.07702, -2.87630, 0.43982, -3.05083], dtype=np.float64)
FR3V2_Q_UPPER = np.array([2.90074, 1.83609, 2.90074, -0.11694, 2.87630, 4.62163, 3.05083], dtype=np.float64)
FR3V2_EFFORT_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)


@dataclass(frozen=True)
class FR3DuoMountSpec:
    """Official stationary FR3 Duo torso + slanted shoulders + head camera mount."""

    base_world_xyz: Tuple[float, float, float] = (-0.34, 0.0, 1.05)
    base_world_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Inverse of mounting_point_offset (-0.037, 0, -0.05) -> fr3_duo_mount_origin
    mount_origin_xyz: Tuple[float, float, float] = (0.037, 0.0, 0.05)
    left_shoulder_xyz: Tuple[float, float, float] = (0.0, 0.05018, 0.0)
    left_shoulder_rpy: Tuple[float, float, float] = (-0.89334809, -0.17456074, -0.46334506)
    right_shoulder_xyz: Tuple[float, float, float] = (0.0, -0.05018, 0.0)
    right_shoulder_rpy: Tuple[float, float, float] = (0.89334809, -0.17456074, 0.46334506)
    head_link_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.167)
    head_cam_xyz: Tuple[float, float, float] = (0.042463788936189344, -0.014113, 0.22352590079539492)
    head_cam_rpy: Tuple[float, float, float] = (0.0, 0.7156, 0.0)
    tcp_z_in_hand: float = 0.1304  # Center of GelSight Mini optical pad mounted on Panda-Adapter-GS-Mini

    def T_world_base(self) -> np.ndarray:
        return make_transform(self.base_world_xyz, self.base_world_rpy)

    def T_world_arm_base(self, side: str) -> np.ndarray:
        T_wb = self.T_world_base()
        T_bo = make_transform(self.mount_origin_xyz, (0.0, 0.0, 0.0))
        if side == "left":
            T_os = make_transform(self.left_shoulder_xyz, self.left_shoulder_rpy)
        elif side == "right":
            T_os = make_transform(self.right_shoulder_xyz, self.right_shoulder_rpy)
        else:
            raise ValueError(f"Unknown arm side: {side!r}")
        return T_wb @ T_bo @ T_os

    def T_world_head_camera(self) -> np.ndarray:
        T_wb = self.T_world_base()
        T_head = make_transform(self.head_link_xyz, (0.0, 0.0, 0.0))
        T_cam = make_transform(self.head_cam_xyz, self.head_cam_rpy)
        return T_wb @ T_head @ T_cam


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    return T


class FR3ArmKinematics:
    """Exact analytical FK, geometric Jacobian, damped-LS IK, and torque<->wrench projection for FR3v2.1."""

    def __init__(self, T_world_arm_base: np.ndarray, tcp_z_in_hand: float = 0.1304) -> None:
        self.T_world_base = np.asarray(T_world_arm_base, dtype=np.float64)
        self.T_base_world = invert_transform(self.T_world_base)
        self.tcp_z_in_hand = float(tcp_z_in_hand)
        self._T_joints = [make_transform(xyz, rpy) for xyz, rpy in FR3V2_JOINTS]
        self._T_flange = make_transform(FR3V2_JOINT8_XYZ, (0.0, 0.0, 0.0))
        self._T_hand = make_transform((0.0, 0.0, 0.0), FR3V2_HAND_RPY)
        self._T_tcp = make_transform((0.0, 0.0, self.tcp_z_in_hand), (0.0, 0.0, 0.0))

    def fk_all_frames(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (T_world_tcp, joint_origins_w (7,3), joint_axes_w (7,3))."""
        q = np.asarray(q, dtype=np.float64).reshape(7)
        T = self.T_world_base.copy()
        origins = np.zeros((7, 3), dtype=np.float64)
        axes = np.zeros((7, 3), dtype=np.float64)
        for i in range(7):
            T = T @ self._T_joints[i]
            origins[i] = T[:3, 3]
            axes[i] = T[:3, 2]
            T = T @ _rot_z(float(q[i]))
        T_hand = T @ self._T_flange @ self._T_hand
        T_tcp = T_hand @ self._T_tcp
        return T_tcp, origins, axes

    def fk_tcp_pose_w(self, q: np.ndarray) -> np.ndarray:
        """Return TCP world pose [x, y, z, qx, qy, qz, qw]."""
        T_tcp, _, _ = self.fk_all_frames(q)
        p = T_tcp[:3, 3]
        quat = matrix_to_quat_xyzw(T_tcp[:3, :3])
        return np.concatenate([p, quat]).astype(np.float64)

    def jacobian_world(self, q: np.ndarray) -> np.ndarray:
        """Return 6x7 geometric Jacobian mapping q_dot -> [v_w; omega_w] at TCP."""
        T_tcp, origins, axes = self.fk_all_frames(q)
        p_ee = T_tcp[:3, 3]
        J = np.zeros((6, 7), dtype=np.float64)
        for i in range(7):
            J[:3, i] = np.cross(axes[i], p_ee - origins[i])
            J[3:, i] = axes[i]
        return J

    def solve_ik(
        self,
        target_pos_w: np.ndarray,
        target_rot_w: np.ndarray,
        q_init: np.ndarray,
        max_iters: int = 80,
        pos_tol: float = 1e-4,
        rot_tol: float = 5e-4,
        damping: float = 0.03,
        nullspace_q: np.ndarray | None = None,
        nullspace_gain: float = 0.08,
    ) -> Tuple[np.ndarray, bool, float, float]:
        """Damped least-squares IK with joint-limit projection and posture nullspace regularization."""
        p_des = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
        R_des = np.asarray(target_rot_w, dtype=np.float64).reshape(3, 3)
        q = np.clip(np.asarray(q_init, dtype=np.float64).reshape(7).copy(), FR3V2_Q_LOWER + 1e-3, FR3V2_Q_UPPER - 1e-3)
        q_ref = q.copy() if nullspace_q is None else np.asarray(nullspace_q, dtype=np.float64).reshape(7)

        pos_err_norm = float("inf")
        rot_err_norm = float("inf")
        I6 = np.eye(6, dtype=np.float64)
        I7 = np.eye(7, dtype=np.float64)

        for _ in range(max_iters):
            T_tcp, origins, axes = self.fk_all_frames(q)
            p_cur = T_tcp[:3, 3]
            R_cur = T_tcp[:3, :3]
            e_p = p_des - p_cur
            R_err = R_des @ R_cur.T
            # Exact log-map rotation vector for small/moderate errors
            skew = 0.5 * (R_err - R_err.T)
            sin_vec = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)
            sin_norm = float(np.linalg.norm(sin_vec))
            cos_th = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
            if sin_norm > 1e-9:
                theta = math.atan2(sin_norm, cos_th)
                e_r = (theta / sin_norm) * sin_vec
            else:
                e_r = sin_vec

            pos_err_norm = float(np.linalg.norm(e_p))
            rot_err_norm = float(np.linalg.norm(e_r))
            if pos_err_norm <= pos_tol and rot_err_norm <= rot_tol:
                return q, True, pos_err_norm, rot_err_norm

            J = np.zeros((6, 7), dtype=np.float64)
            for i in range(7):
                J[:3, i] = np.cross(axes[i], p_cur - origins[i])
                J[3:, i] = axes[i]

            err = np.concatenate([e_p, e_r])
            JJt = J @ J.T + (damping * damping) * I6
            J_pinv = J.T @ np.linalg.solve(JJt, I6)
            dq = J_pinv @ err
            if nullspace_gain > 0.0:
                N_proj = I7 - J_pinv @ J
                dq += nullspace_gain * (N_proj @ (q_ref - q))
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q = np.clip(q + dq, FR3V2_Q_LOWER + 1e-3, FR3V2_Q_UPPER - 1e-3)

        return q, (pos_err_norm <= 2e-3 and rot_err_norm <= 1e-2), pos_err_norm, rot_err_norm

    def external_wrench_to_joint_torques(self, q: np.ndarray, wrench_world: np.ndarray) -> np.ndarray:
        """Map external 6D TCP wrench [F_w; tau_w] -> native FR3 7-axis joint torque J^T @ wrench."""
        J = self.jacobian_world(q)
        tau = J.T @ np.asarray(wrench_world, dtype=np.float64).reshape(6)
        return np.clip(tau, -FR3V2_EFFORT_LIMIT, FR3V2_EFFORT_LIMIT)

    def estimate_wrist_wrench_from_joint_torques(
        self,
        q: np.ndarray,
        tau_ext: np.ndarray,
        damping: float = 0.05,
        rng: np.random.Generator | None = None,
        force_noise_n: float = 0.35,
        torque_noise_nm: float = 0.025,
    ) -> np.ndarray:
        """Estimate 6-axis wrist wrench from FR3 joint torques via damped Jacobian pseudoinverse.

        Strictly distinct from native 1 kHz joint torques (models real Franka O_F_ext_hat_K
        ill-conditioning near singularities and realistic joint-friction estimation noise).
        """
        J = self.jacobian_world(q)
        JJt = J @ J.T + (damping * damping) * np.eye(6, dtype=np.float64)
        w_hat = np.linalg.solve(JJt, J @ np.asarray(tau_ext, dtype=np.float64).reshape(7))
        if rng is not None:
            w_hat[:3] += rng.normal(0.0, force_noise_n, size=3)
            w_hat[3:] += rng.normal(0.0, torque_noise_nm, size=3)
        return w_hat.astype(np.float32)

    def project_wrenches_batch(
        self,
        q: np.ndarray,
        wrenches_world: np.ndarray,
        damping: float = 0.05,
        rng: np.random.Generator | None = None,
        force_noise_n: float = 0.35,
        torque_noise_nm: float = 0.025,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized batch mapping (N, 6) TCP wrenches -> native joint torques (N, 7) + est wrist wrenches (N, 6)."""
        W = np.asarray(wrenches_world, dtype=np.float64)
        J = self.jacobian_world(q)
        tau = np.clip(W @ J, -FR3V2_EFFORT_LIMIT[None, :], FR3V2_EFFORT_LIMIT[None, :])
        JJt = J @ J.T + (damping * damping) * np.eye(6, dtype=np.float64)
        w_hat = np.linalg.solve(JJt, J @ tau.T).T
        if rng is not None:
            w_hat[:, :3] += rng.normal(0.0, force_noise_n, size=(len(W), 3))
            w_hat[:, 3:] += rng.normal(0.0, torque_noise_nm, size=(len(W), 3))
        return tau.astype(np.float32), w_hat.astype(np.float32)


def make_fr3_duo_kinematics(spec: FR3DuoMountSpec | None = None) -> Dict[str, FR3ArmKinematics]:
    spec = spec or FR3DuoMountSpec()
    return {
        "left": FR3ArmKinematics(spec.T_world_arm_base("left"), tcp_z_in_hand=spec.tcp_z_in_hand),
        "right": FR3ArmKinematics(spec.T_world_arm_base("right"), tcp_z_in_hand=spec.tcp_z_in_hand),
    }
