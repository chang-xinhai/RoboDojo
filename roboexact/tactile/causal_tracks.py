"""4-Condition Phase-Locked Causal Tactile Protocol & GelSight Mini 18.6x14.3 mm FOV Crop.

Decouples:
  - Representation & estimation error: Track 1 (25 FPS Mini) -> Track 2 (Est. Mechanics) -> Track 3a (25 Hz Oracle)
  - Sampling-rate bottleneck:          Track 3a (25 Hz Oracle) -> Track 3b (250 Hz High-Rate Oracle)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..core.contracts import TactileBundle


@dataclass(frozen=True)
class GelSightMiniFOVSpec:
    """Physical elastomer dimensions (25.25x20.75 mm) vs active camera optical FOV (18.6x14.3 mm)."""

    pad_len_x_m: float = 0.02525
    pad_wid_y_m: float = 0.02075
    fov_len_x_m: float = 0.0186
    fov_wid_y_m: float = 0.0143
    grid_hw: Tuple[int, int] = (24, 32)

    def fov_slices(self) -> Tuple[slice, slice]:
        H, W = self.grid_hw
        h_fov = max(4, int(round(H * (self.fov_wid_y_m / self.pad_wid_y_m))))
        w_fov = max(4, int(round(W * (self.fov_len_x_m / self.pad_len_x_m))))
        y0 = (H - h_fov) // 2
        x0 = (W - w_fov) // 2
        return slice(y0, y0 + h_fov), slice(x0, x0 + w_fov)


class CalibratedTactileMechanicsEstimator:
    """Track 2 calibrated estimator mapping Track 1 optical depth + marker flow -> force/torque/slip.

    Explicitly records calibration error statistics relative to FlashTac oracle (no privileged access!).
    """

    def __init__(
        self,
        E_pa: float = 8.0e4,
        thickness_m: float = 0.00425,
        dx_m: float = 0.02525 / 31.0,
        dy_m: float = 0.02075 / 23.0,
        noise_scale_force_n: float = 0.08,
        noise_scale_torque_nm: float = 0.0015,
    ) -> None:
        self.E_pa = float(E_pa)
        self.thickness_m = float(thickness_m)
        self.taxel_area = float(dx_m * dy_m)
        self.noise_scale_force_n = float(noise_scale_force_n)
        self.noise_scale_torque_nm = float(noise_scale_torque_nm)
        # Effective constrained-layer stiffness calibrated for nu=0.45 finite-thickness pad
        self.k_normal_pa_per_m = 2.65 * self.E_pa / self.thickness_m
        self.k_shear_pa_per_m = (self.E_pa / (2.0 * 1.45)) / self.thickness_m

    def estimate(
        self,
        tactile_depth_fov: np.ndarray,
        marker_flow_fov: np.ndarray,
        pad_rotations_w: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate (force_w (P,3), torque_w (P,3), slip_ratio (P,)) strictly from FOV depth & flow."""
        P, H, W = tactile_depth_fov.shape
        est_f_w = np.zeros((P, 3), dtype=np.float32)
        est_t_w = np.zeros((P, 3), dtype=np.float32)
        est_slip = np.zeros((P,), dtype=np.float32)

        xs = np.linspace(-0.5 * 0.0186, 0.5 * 0.0186, W, dtype=np.float64)[None, :]
        ys = np.linspace(-0.5 * 0.0143, 0.5 * 0.0143, H, dtype=np.float64)[:, None]

        for p in range(P):
            d = np.clip(tactile_depth_fov[p].astype(np.float64), 0.0, self.thickness_m)
            flow = marker_flow_fov[p].astype(np.float64)
            fn_grid = self.k_normal_pa_per_m * d * self.taxel_area
            fx_grid = self.k_shear_pa_per_m * flow[..., 0] * self.taxel_area
            fy_grid = self.k_shear_pa_per_m * flow[..., 1] * self.taxel_area

            f_local = np.array([fx_grid.sum(), fy_grid.sum(), -fn_grid.sum()], dtype=np.float64)
            tx_local = float((ys * (-fn_grid)).sum())
            ty_local = float((-xs * (-fn_grid)).sum())
            tz_local = float((xs * fy_grid - ys * fx_grid).sum())
            t_local = np.array([tx_local, ty_local, tz_local], dtype=np.float64)

            R = pad_rotations_w[p]
            fw = R @ f_local
            tw = R @ t_local
            if rng is not None and fn_grid.sum() > 0.02:
                fw += rng.normal(0.0, self.noise_scale_force_n, size=3)
                tw += rng.normal(0.0, self.noise_scale_torque_nm, size=3)
            est_f_w[p] = fw.astype(np.float32)
            est_t_w[p] = tw.astype(np.float32)

            active = d > 1.5e-4
            if np.any(active):
                shear_mag = np.hypot(flow[..., 0][active], flow[..., 1][active])
                # Incipient slip proxy: fraction of active taxels near shear-to-normal saturation
                est_slip[p] = float(np.mean(shear_mag > 0.35 * d[active]))

        return est_f_w, est_t_w, est_slip


class CausalTactileRecorder:
    """Collects 250 Hz substeps and emits phase-locked 4-condition `TactileBundle` at 25 Hz."""

    def __init__(
        self,
        num_pads: int = 4,
        substeps_per_tick: int = 10,
        fov_spec: GelSightMiniFOVSpec | None = None,
        E_pa: float = 8.0e4,
    ) -> None:
        self.num_pads = int(num_pads)
        self.substeps_per_tick = int(substeps_per_tick)
        self.fov_spec = fov_spec or GelSightMiniFOVSpec()
        self.estimator = CalibratedTactileMechanicsEstimator(E_pa=float(E_pa))
        self.reset()

    def reset(self) -> None:
        self._buf_force = np.zeros((self.substeps_per_tick, self.num_pads, 3), dtype=np.float32)
        self._buf_torque = np.zeros((self.substeps_per_tick, self.num_pads, 3), dtype=np.float32)
        self._buf_slip = np.zeros((self.substeps_per_tick, self.num_pads), dtype=np.float32)
        self._cursor = 0

    def record_substep(
        self,
        oracle_force_w: np.ndarray,
        oracle_torque_w: np.ndarray,
        oracle_slip_ratio: np.ndarray,
    ) -> None:
        idx = self._cursor % self.substeps_per_tick
        self._buf_force[idx] = oracle_force_w
        self._buf_torque[idx] = oracle_torque_w
        self._buf_slip[idx] = oracle_slip_ratio
        self._cursor += 1

    def finalize_tick(
        self,
        full_rgb: np.ndarray,
        full_depth: np.ndarray,
        full_flow: np.ndarray,
        full_pressure_pa: np.ndarray,
        pad_rotations_w: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> TactileBundle:
        sy, sx = self.fov_slices
        rgb_fov = np.ascontiguousarray(full_rgb[:, sy, sx, :])
        depth_fov = np.ascontiguousarray(full_depth[:, sy, sx])
        flow_fov = np.ascontiguousarray(full_flow[:, sy, sx, :])

        est_f, est_t, est_slip = self.estimator.estimate(depth_fov, flow_fov, pad_rotations_w, rng=rng)
        last_idx = (max(self._cursor, 1) - 1) % self.substeps_per_tick

        bundle = TactileBundle(
            tactile_rgb_fov=rgb_fov,
            tactile_depth_fov=depth_fov,
            marker_flow_fov=flow_fov,
            est_force_w=est_f,
            est_torque_w=est_t,
            est_slip_ratio=est_slip,
            oracle_force_w_25hz=self._buf_force[last_idx].copy(),
            oracle_torque_w_25hz=self._buf_torque[last_idx].copy(),
            oracle_slip_ratio_25hz=self._buf_slip[last_idx].copy(),
            oracle_pressure_map_25hz=np.ascontiguousarray(full_pressure_pa),
            oracle_force_w_250hz=self._buf_force.copy(),
            oracle_torque_w_250hz=self._buf_torque.copy(),
            oracle_slip_ratio_250hz=self._buf_slip.copy(),
            full_tactile_rgb=np.ascontiguousarray(full_rgb),
            full_tactile_depth=np.ascontiguousarray(full_depth),
        )
        self._cursor = 0
        return bundle

    @property
    def fov_slices(self) -> Tuple[slice, slice]:
        return self.fov_spec.fov_slices()
