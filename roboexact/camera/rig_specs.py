"""100% Authentic Commercial Camera Rig Specs (Intel RealSense D435i + 2x D405).

Strict Invariants (verified by `tests/test_camera_specs.py`):
  - Head D435i: OV2740 RGB (69.4x42.5 deg @ 16:9) + OV9282 Active-IR stereo (50 mm baseline,
    87x58 deg @ 848x480 [MinZ=195 mm] OR 75x62 deg @ 640x480) + 850 nm dot projector + align_to_color.
  - Wrist 2x D405: OV9782 IR-cut passive stereo (18 mm baseline, NO IR projector, 42x42x23 mm chassis),
    STRICTLY LOCKED at 848x480 native stereo (MinZ=70 mm, 84x58 deg FOV) — 480x270 FORBIDDEN!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class PinholeIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    hfov_deg: float
    vfov_deg: float

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float, vfov_deg: float) -> "PinholeIntrinsics":
        fx = (0.5 * width) / math.tan(0.5 * math.radians(hfov_deg))
        fy = (0.5 * height) / math.tan(0.5 * math.radians(vfov_deg))
        return cls(
            width=int(width),
            height=int(height),
            fx=float(fx),
            fy=float(fy),
            cx=0.5 * width,
            cy=0.5 * height,
            hfov_deg=float(hfov_deg),
            vfov_deg=float(vfov_deg),
        )

    def K_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def usd_aperture_and_focal_mm(self, horizontal_aperture_mm: float = 24.0) -> Tuple[float, float, float]:
        """Convert exact pinhole FOV to USD Camera (focal_length_mm, horiz_aperture_mm, vert_aperture_mm)."""
        focal_mm = horizontal_aperture_mm * self.fx / float(self.width)
        vert_aperture_mm = horizontal_aperture_mm * (self.height / float(self.width)) * (self.fx / self.fy)
        return float(focal_mm), float(horizontal_aperture_mm), float(vert_aperture_mm)


@dataclass(frozen=True)
class RealSenseD435iSpec:
    """Authentic Intel RealSense D435i (Head: RGB + OV9282 Active-IR Stereo + 6-DoF IMU)."""

    rgb_resolution: Tuple[int, int] = (848, 480)
    ir_resolution: Tuple[int, int] = (848, 480)
    baseline_m: float = 0.050
    rgb_to_ir_left_x_m: float = 0.015
    min_z_m: float = 0.195
    max_z_m: float = 3.000
    projector_wavelength_nm: int = 850
    projector_enabled: bool = True
    align_to_color: bool = True

    def __post_init__(self) -> None:
        if self.ir_resolution not in ((848, 480), (640, 480)):
            raise ValueError(f"Unsupported D435i OV9282 IR resolution {self.ir_resolution}; must be (848,480) or (640,480).")
        if abs(self.baseline_m - 0.050) > 1e-6:
            raise ValueError("RealSense D435i stereo baseline must remain authentic 0.050 m.")

    @property
    def rgb_intrinsics(self) -> PinholeIntrinsics:
        w, h = self.rgb_resolution
        # Official D435i OV2740 FOV: 69.4x42.5 deg for 16:9; 4:3 (640x480) crops horizontal FOV proportionally!
        if abs((w / h) - (16.0 / 9.0)) < 0.05:
            return PinholeIntrinsics.from_fov(w, h, 69.4, 42.5)
        hfov_43 = math.degrees(2.0 * math.atan(math.tan(math.radians(42.5 * 0.5)) * (w / h)))
        return PinholeIntrinsics.from_fov(w, h, hfov_43, 42.5)

    @property
    def ir_intrinsics(self) -> PinholeIntrinsics:
        w, h = self.ir_resolution
        if (w, h) == (848, 480):
            return PinholeIntrinsics.from_fov(848, 480, 87.0, 58.0)
        return PinholeIntrinsics.from_fov(640, 480, 75.0, 62.0)


@dataclass(frozen=True)
class RealSenseD405Spec:
    """Authentic Intel RealSense D405 (Dual Wrists: IR-cut passive RGB stereo, strictly locked 848x480)."""

    resolution: Tuple[int, int] = (848, 480)
    baseline_m: float = 0.018
    min_z_m: float = 0.070
    max_z_m: float = 0.500
    ir_cut_filter: bool = True
    ir_projector: bool = False
    chassis_size_xyz_m: Tuple[float, float, float] = (0.042, 0.042, 0.023)

    def __post_init__(self) -> None:
        if self.resolution != (848, 480):
            raise ValueError(
                f"RealSense D405 native stereo resolution is strictly locked to (848, 480) [MinZ=70 mm]; got {self.resolution}!"
            )
        if abs(self.baseline_m - 0.018) > 1e-6:
            raise ValueError("RealSense D405 stereo baseline must remain authentic 0.018 m.")
        if abs(self.min_z_m - 0.070) > 1e-6:
            raise ValueError("RealSense D405 native 848x480 MinZ must remain authentic 0.070 m.")
        if not self.ir_cut_filter or self.ir_projector:
            raise ValueError("RealSense D405 has NO IR projector and MUST keep its IR-cut filter.")

    @property
    def intrinsics(self) -> PinholeIntrinsics:
        return PinholeIntrinsics.from_fov(848, 480, 84.0, 58.0)


@dataclass(frozen=True)
class CommercialCameraRigSpec:
    """Complete 7-viewport authentic commercial camera rig for RoboExact."""

    head: RealSenseD435iSpec = RealSenseD435iSpec()
    left_wrist: RealSenseD405Spec = RealSenseD405Spec()
    right_wrist: RealSenseD405Spec = RealSenseD405Spec()
    total_viewports: int = 7

    def summary_dict(self) -> Dict[str, object]:
        return {
            "total_viewports": self.total_viewports,
            "head_d435i": {
                "rgb": self.head.rgb_intrinsics.__dict__,
                "ir_stereo": self.head.ir_intrinsics.__dict__,
                "baseline_m": self.head.baseline_m,
                "min_z_m": self.head.min_z_m,
                "projector_wavelength_nm": self.head.projector_wavelength_nm,
            },
            "wrist_d405": {
                "stereo": self.left_wrist.intrinsics.__dict__,
                "baseline_m": self.left_wrist.baseline_m,
                "min_z_m": self.left_wrist.min_z_m,
                "ir_projector": self.left_wrist.ir_projector,
                "chassis_size_xyz_m": list(self.left_wrist.chassis_size_xyz_m),
            },
        }
