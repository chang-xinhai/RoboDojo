"""Shared bimanual motion planning, tactile grasp regulation, and tactile geometry utilities.

Strictly non-privileged: operates ONLY on `ObservationPacket`, `FR3ArmKinematics`,
and optional `CuRoboV2ArmPlanner` instances. Zero access to simulator state or hidden task latents.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.contracts import ObservationPacket
from ..planner.curobo_v2_planner import CuRoboV2ArmPlanner
from ..robot.fr3_duo_builder import DEFAULT_HOME_Q_LEFT, DEFAULT_HOME_Q_RIGHT
from ..robot.kinematics import FR3ArmKinematics, make_fr3_duo_kinematics, quat_xyzw_to_matrix

OPEN_GAP_M = 0.068
MAX_GAP_M = 0.084


def smooth5(u: float | np.ndarray) -> float | np.ndarray:
    """C2 quintic minimum-jerk interpolation on u in [0, 1]."""
    c = np.clip(u, 0.0, 1.0)
    return c * c * c * (10.0 - 15.0 * c + 6.0 * c * c)


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(a))
    if n < eps:
        raise ValueError("Cannot normalize near-zero vector")
    return a / n


def hand_rot_from_z_and_y(z_axis_w: np.ndarray, y_hint_w: np.ndarray) -> np.ndarray:
    """Build right-handed Franka hand rotation R_w = [x, y, z] where:
      +Z_hand = approach / distal finger direction (toward TCP)
      +Y_hand = jaw axis (finger1 moves +Y, finger2 moves -Y; gels face inward ±Y)
      +X_hand = Y x Z (D405 wrist camera sits on +X_hand side!)
    """
    ez = normalize(z_axis_w)
    yh = np.asarray(y_hint_w, dtype=np.float64).reshape(3)
    ey = yh - float(np.dot(yh, ez)) * ez
    if float(np.linalg.norm(ey)) < 1e-6:
        raise ValueError("y_hint_w is parallel to z_axis_w")
    ey = normalize(ey)
    ex = normalize(np.cross(ey, ez))
    ey = normalize(np.cross(ez, ex))
    R = np.column_stack([ex, ey, ez])
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-5
    return R


def hand_rot_from_z_and_x(z_axis_w: np.ndarray, x_hint_w: np.ndarray) -> np.ndarray:
    """Build right-handed Franka hand rotation R_w = [x, y, z] specifying +Z_hand and +X_hand (D405 side)."""
    ez = normalize(z_axis_w)
    xh = np.asarray(x_hint_w, dtype=np.float64).reshape(3)
    ex = xh - float(np.dot(xh, ez)) * ez
    if float(np.linalg.norm(ex)) < 1e-6:
        raise ValueError("x_hint_w is parallel to z_axis_w")
    ex = normalize(ex)
    ey = normalize(np.cross(ez, ex))
    ex = normalize(np.cross(ey, ez))
    R = np.column_stack([ex, ey, ez])
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-5
    return R


class ArmMotionDriver:
    """Clean single-arm trajectory & sub-mm IK driver supporting cuRoboV2-Fast + geodesic Cartesian."""

    def __init__(
        self,
        side: str,
        planner: Optional[CuRoboV2ArmPlanner] = None,
        kin: Optional[FR3ArmKinematics] = None,
    ) -> None:
        self.side = side
        self.planner = planner
        self.kin = kin if kin is not None else make_fr3_duo_kinematics()[side]
        self._path: Optional[Deque[np.ndarray]] = None
        self.q_cmd: Optional[np.ndarray] = None
        self.gap_cmd: float = OPEN_GAP_M

    def reset(self) -> None:
        self._path = None
        self.q_cmd = None
        self.gap_cmd = OPEN_GAP_M

    def clear_path(self) -> None:
        self._path = None

    def update_obstacles(self, cuboids: List[Dict[str, object]]) -> None:
        if self.planner is not None:
            self.planner.update_obstacles(cuboids)

    def solve_ik(
        self,
        pos_w: np.ndarray,
        rot_w: np.ndarray,
        q_seed: np.ndarray,
        nullspace_q: Optional[np.ndarray] = None,
        nullspace_gain: float = 0.02,
        pos_tol: float = 1e-5,
        rot_tol: float = 5e-5,
        strict_pos_m: float = 0.0015,
        strict_rot_rad: float = 0.008,
        allow_branch_jump: bool = True,
        label: str = "",
    ) -> np.ndarray:
        q_home = DEFAULT_HOME_Q_LEFT if self.side == "left" else DEFAULT_HOME_Q_RIGHT
        seeds = (
            (q_seed, 0.018, nullspace_gain),
            (q_seed, 0.028, 0.0),
        )
        if allow_branch_jump:
            seeds = seeds + (
                (q_home, 0.020, 0.0),
                (q_home + np.array([0.0, 0.25, 0.0, 0.2, 0.0, 0.25, -0.5]), 0.025, 0.0),
            )
        best = None
        for seed_i, (qs, damp, nsg) in enumerate(seeds):
            q_try, ok_try, dp_try, dr_try = self.kin.solve_ik(
                pos_w,
                rot_w,
                qs,
                max_iters=140 if seed_i == 0 else 180,
                pos_tol=pos_tol,
                rot_tol=rot_tol,
                damping=damp,
                nullspace_q=nullspace_q if nsg > 0.0 else None,
                nullspace_gain=nsg,
            )
            if ok_try and dp_try <= strict_pos_m and dr_try <= strict_rot_rad:
                if allow_branch_jump or float(np.max(np.abs(q_try - q_seed))) <= 0.40:
                    return q_try
            if best is None or (dp_try + 0.1 * dr_try) < (best[2] + 0.1 * best[3]):
                best = (q_try, ok_try, dp_try, dr_try)
        assert best is not None
        if not allow_branch_jump and best[2] <= 0.004 and best[3] <= 0.02:
            return best[0]
        raise RuntimeError(
            f"[{self.side}:{label}] IK failed (dp={best[2]*1000:.3f} mm, dr={best[3]:.5f} rad)"
        )

    def _geodesic_ik_path(
        self,
        q_start: np.ndarray,
        pos_w: np.ndarray,
        rot_w: np.ndarray,
        steps: int,
        joint_space: bool = False,
        label: str = "",
    ) -> List[np.ndarray]:
        prog = smooth5(np.linspace(0.0, 1.0, max(2, steps) + 1)[1:])
        if joint_space:
            q_end = self.solve_ik(pos_w, rot_w, q_start, label=label)
            return [q_start + float(u) * (q_end - q_start) for u in prog]
        T0, _, _ = self.kin.fk_all_frames(q_start)
        p0, R0 = T0[:3, 3], T0[:3, :3]
        rotvec = Rotation.from_matrix(rot_w @ R0.T).as_rotvec()
        path: List[np.ndarray] = []
        q_prev = q_start.copy()
        for u in prog:
            R_u = Rotation.from_rotvec(float(u) * rotvec).as_matrix() @ R0
            p_u = p0 + float(u) * (pos_w - p0)
            q_prev = self.solve_ik(p_u, R_u, q_prev, nullspace_gain=0.0, allow_branch_jump=False, label=label)
            path.append(q_prev)
        return path

    def step_to_pose(
        self,
        obs: ObservationPacket,
        pos_w: np.ndarray,
        rot_w: np.ndarray,
        steps: int,
        *,
        free: bool = False,
        require_curobo: bool = False,
        pos_arrive_m: float = 0.0012,
        rot_arrive_frob: float = 0.012,
        label: str = "",
    ) -> bool:
        """Advance one tick along planned trajectory toward `(pos_w, rot_w)`. Returns True once arrived."""
        q_now = np.asarray(obs.q_left if self.side == "left" else obs.q_right, dtype=np.float64)
        tcp = obs.ee_pose_left_w if self.side == "left" else obs.ee_pose_right_w
        if self.q_cmd is None:
            self.q_cmd = q_now.copy()

        if self._path is None:
            if self.planner is None:
                path = self._geodesic_ik_path(q_now, pos_w, rot_w, steps, joint_space=free, label=label)
            else:
                if free:
                    res = self.planner.plan_to_tcp_pose(q_now, pos_w, rot_w, min_steps=steps)
                    if require_curobo and res.planner_backend == "analytical_ik_fallback":
                        raise RuntimeError(f"[{self.side}:{label}] cuRobo collision-checked path unavailable")
                else:
                    res = self.planner.plan_cartesian_linear(q_now, pos_w, rot_w, num_steps=steps)
                if not res.success or len(res.trajectory_q) == 0:
                    path = self._geodesic_ik_path(q_now, pos_w, rot_w, steps, joint_space=free, label=label)
                else:
                    path = [np.asarray(row, dtype=np.float64) for row in res.trajectory_q]
                    path[-1] = self.solve_ik(pos_w, rot_w, path[-1], nullspace_gain=0.0, label=label)
            self._path = deque(path)

        if self._path:
            self.q_cmd = self._path.popleft()
            return False

        dp = float(np.linalg.norm(np.asarray(tcp[:3], dtype=np.float64) - pos_w))
        dr = float(np.linalg.norm(quat_xyzw_to_matrix(tcp[3:7]) - rot_w))
        if dp <= pos_arrive_m and dr <= rot_arrive_frob:
            self._path = None
            return True
        return False


def pad_indices_for_side(side: str) -> Tuple[int, int]:
    return (0, 1) if side == "left" else (2, 3)


def regulate_bilateral_pinch(
    obs: ObservationPacket,
    side: str,
    cur_gap_m: float,
    nominal_gap_m: float,
    *,
    close_ticks: int = 0,
    ramp_ticks: int = 10,
    min_load_n: float = 5.0,
    max_load_n: float = 14.0,
    max_depth_m: float = 0.00185,
    gap_margin_m: float = 0.0012,
    start_gap_m: float = OPEN_GAP_M,
) -> Tuple[float, bool, float, float]:
    """Closed-loop GelSight Mini bilateral pinch force/depth/slip regulator.

    Returns `(new_gap_m, grasp_secure, min_normal_load_n, max_slip_ratio)`.
    """
    p0, p1 = pad_indices_for_side(side)
    tcp = obs.ee_pose_left_w if side == "left" else obs.ee_pose_right_w
    jaw = quat_xyzw_to_matrix(tcp[3:7])[:, 1]
    f0 = np.asarray(obs.tactile.oracle_force_w_25hz[p0], dtype=np.float64)
    f1 = np.asarray(obs.tactile.oracle_force_w_25hz[p1], dtype=np.float64)
    # Pad 0 sits at +Y_hand (normal -Y), pushes -Y on object -> reaction on pad is +Y.
    # Pad 1 sits at -Y_hand (normal +Y), pushes +Y on object -> reaction on pad is -Y.
    loads = np.array([float(f0 @ jaw), float(-f1 @ jaw)], dtype=np.float64)
    depths = np.array(
        [
            float(np.max(obs.tactile.tactile_depth_fov[p0])),
            float(np.max(obs.tactile.tactile_depth_fov[p1])),
        ],
        dtype=np.float64,
    )
    slip = float(max(obs.tactile.oracle_slip_ratio_25hz[p0], obs.tactile.oracle_slip_ratio_25hz[p1]))

    if 0 < close_ticks <= ramp_ticks:
        u = float(smooth5(close_ticks / float(ramp_ticks)))
        gap = start_gap_m + (nominal_gap_m - start_gap_m) * u
        return float(gap), False, float(loads.min()), slip

    gap = float(cur_gap_m)
    if float(loads.max()) > max_load_n or float(depths.max()) > max_depth_m:
        gap += 0.00012
    elif float(loads.min()) < min_load_n or slip > 0.18:
        gap -= 0.00012
    gap = float(np.clip(gap, max(0.008, nominal_gap_m - gap_margin_m), min(MAX_GAP_M, nominal_gap_m + gap_margin_m)))
    secure = bool(float(loads.min()) >= min_load_n * 0.80 and float(depths.min()) > 0.00004 and slip < 0.30)
    return gap, secure, float(loads.min()), slip


def compute_hex_vs_circle_tactile_score(depth_map_m: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Classify a `12 mm` hex boss vs smooth circular boss purely from Track 1 GelSight Mini optical depth.

    Uses physical Fourier 6th-order angular harmonic (`m=6` / `m=0`) of the outer contact contour
    radius `r(theta)` plus corner-to-flat radius ratio `(r_max - r_min) / r_mean`:
      - Ideal circle: `r(theta) = const` -> `hex_harmonic_6 ≈ 0.00`, `radial_spread ≈ 0.00`
      - Ideal `12 mm` regular hexagon: `r_corner / r_flat = 2/sqrt(3) = 1.1547`,
        strong `m=6` Fourier amplitude (`~0.04–0.07` even under 4.25 mm elastomer smoothing!).

    Returns `(score, diagnostics)` where higher `score` => sharper hexagonal signature.
    """
    d = np.asarray(depth_map_m, dtype=np.float64)
    dmax = float(np.max(d))
    if dmax < 0.00012:
        return 0.0, {"dmax_mm": dmax * 1e3, "hex_m6": 0.0, "radial_cv": 0.0, "area_frac": 0.0}

    # Physical FOV pixel spacing: W (cols, axis=1) = 18.6 mm, H (rows, axis=0) = 14.3 mm
    from scipy.ndimage import zoom

    if d.shape[0] < 64:
        d = zoom(d, (4.0, 4.0), order=3, mode="nearest")
        d = np.maximum(d, 0.0)
        dmax = float(np.max(d))
    H, W = d.shape
    ys = (np.arange(H, dtype=np.float64) + 0.5) * (0.0143 / H)
    xs = (np.arange(W, dtype=np.float64) + 0.5) * (0.0186 / W)
    XX, YY = np.meshgrid(xs, ys)

    # Contact mask at 25% of peak indentation isolates the outer silhouette of the boss cap
    mask = d >= (0.25 * dmax)
    area_frac = float(np.mean(mask))
    if int(np.sum(mask)) < 12:
        return 0.0, {"dmax_mm": dmax * 1e3, "hex_m6": 0.0, "radial_cv": 0.0, "area_frac": area_frac}

    weights = np.where(mask, d, 0.0)
    wsum = float(np.sum(weights)) + 1e-12
    cx = float(np.sum(XX * weights) / wsum)
    cy = float(np.sum(YY * weights) / wsum)

    dx = XX - cx
    dy = YY - cy
    rr = np.sqrt(dx * dx + dy * dy)
    th = np.arctan2(dy, dx)

    # Sample outer boundary radius r(theta) in 36 angular sectors using the 92nd percentile radius of contact pixels
    n_bins = 36
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    r_theta = np.zeros(n_bins, dtype=np.float64)
    valid_bins = np.zeros(n_bins, dtype=bool)
    r_m = rr[mask]
    th_m = th[mask]
    for b in range(n_bins):
        sel = (th_m >= edges[b]) & (th_m < edges[b + 1])
        if np.any(sel):
            r_theta[b] = float(np.percentile(r_m[sel], 92.0))
            valid_bins[b] = True

    if int(np.sum(valid_bins)) < 24:
        return 0.0, {"dmax_mm": dmax * 1e3, "hex_m6": 0.0, "radial_cv": 0.0, "area_frac": area_frac}

    # Fill any tiny missing angular sector by circular interpolation
    if not np.all(valid_bins):
        idx = np.arange(n_bins)
        good = idx[valid_bins]
        ext_x = np.concatenate([good - n_bins, good, good + n_bins])
        ext_y = np.concatenate([r_theta[valid_bins], r_theta[valid_bins], r_theta[valid_bins]])
        r_theta = np.interp(idx, ext_x, ext_y)

    r_mean = float(np.mean(r_theta)) + 1e-12
    r_norm = (r_theta - r_mean) / r_mean
    fft_mag = np.abs(np.fft.rfft(r_norm)) / (0.5 * n_bins)
    m6 = float(fft_mag[6]) if len(fft_mag) > 6 else 0.0
    m2 = float(fft_mag[2]) if len(fft_mag) > 2 else 0.0
    m4 = float(fft_mag[4]) if len(fft_mag) > 4 else 0.0
    # Pure 6-fold rotational symmetry advantage over ovality/quadrupole distortion
    hex_purity = max(0.0, m6 - 0.35 * max(m2, m4))
    radial_cv = float(np.std(r_norm))

    # Combined physically interpretable hex score
    score = 2.0 * m6 + 1.5 * hex_purity + 0.5 * radial_cv
    return float(score), {
        "dmax_mm": round(dmax * 1e3, 3),
        "hex_m6": round(m6, 5),
        "hex_purity": round(hex_purity, 5),
        "radial_cv": round(radial_cv, 5),
        "area_frac": round(area_frac, 4),
    }
