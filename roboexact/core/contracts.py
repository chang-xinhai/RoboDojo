"""Core typed contracts for RoboExact observations, actions, and strict expert isolation.

CRITICAL ISOLATION INVARIANT:
  `expert_controller.step(obs, visible_state_proxy)` receives ONLY:
    - `obs`: `ObservationPacket` (authentic commercial sensors + causal tactile tracks)
    - `visible_state_proxy`: `VisibleStateProxy` (strictly visible, non-privileged geometry proxy)
  It NEVER receives `env`, `scene`, `model`, `state`, or hidden contact/latent parameters!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ModalitySpec:
    """Controls which sensor channels are exposed to a policy under Sweep A/B/C."""

    name: str = "full_25fps_mini"
    include_head_rgb: bool = True
    include_head_depth: bool = True
    include_wrist_rgb: bool = True
    include_wrist_depth: bool = True
    depth_source: str = "hardware_sgm"  # hardware_sgm | learned_stereo | gt_diagnostic
    include_joint_torque_1khz: bool = True
    include_wrist_ft_estimated: bool = True
    tactile_track: str = "track1_25fps"  # none | pooled | shuffled | track1_25fps | track2_est | track3a_25hz | track3b_250hz


@dataclass
class CameraFrameBundle:
    """Authentic commercial camera outputs (D435i head + 2x D405 wrists)."""

    # Head D435i (OV2740 RGB + OV9282 Active-IR L/R @ 848x480)
    head_rgb: Optional[np.ndarray] = None              # (H, W, 3) uint8
    head_ir_left: Optional[np.ndarray] = None          # (H, W) uint8
    head_ir_right: Optional[np.ndarray] = None         # (H, W) uint8
    head_depth_sgm: Optional[np.ndarray] = None        # (H, W) float32 meters (unmasked, align_to_color)
    head_depth_gt: Optional[np.ndarray] = None         # (H, W) float32 meters (diagnostic upper bound)
    head_imu_accel_gyro: Optional[np.ndarray] = None   # (6,) float32 [ax, ay, az, gx, gy, gz]

    # Dual Wrist D405 (OV9782 IR-cut passive stereo @ locked 848x480, 18 mm baseline)
    left_wrist_rgb_left: Optional[np.ndarray] = None   # (480, 848, 3) uint8
    left_wrist_rgb_right: Optional[np.ndarray] = None  # (480, 848, 3) uint8
    left_wrist_depth_sgm: Optional[np.ndarray] = None  # (480, 848) float32 meters (unmasked)
    left_wrist_depth_gt: Optional[np.ndarray] = None   # (480, 848) float32 meters

    right_wrist_rgb_left: Optional[np.ndarray] = None  # (480, 848, 3) uint8
    right_wrist_rgb_right: Optional[np.ndarray] = None # (480, 848, 3) uint8
    right_wrist_depth_sgm: Optional[np.ndarray] = None # (480, 848) float32 meters (unmasked)
    right_wrist_depth_gt: Optional[np.ndarray] = None  # (480, 848) float32 meters

    intrinsics: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class TactileBundle:
    """4-condition causal tactile observations over the 4 GelSight Mini pads (L-in, L-out, R-in, R-out)."""

    # Track 1: 25 FPS physical-equivalent optical GelSight Mini (cropped to real 18.6x14.3 mm FOV!)
    tactile_rgb_fov: np.ndarray            # (4, H_fov, W_fov, 3) uint8
    tactile_depth_fov: np.ndarray          # (4, H_fov, W_fov) float32 [m]
    marker_flow_fov: np.ndarray            # (4, H_fov, W_fov, 2) float32 [m]

    # Track 2: 25 FPS calibrated estimated mechanics from Track 1
    est_force_w: np.ndarray                # (4, 3) float32 [N]
    est_torque_w: np.ndarray               # (4, 3) float32 [N*m]
    est_slip_ratio: np.ndarray             # (4,) float32 [0, 1]

    # Track 3a: 25 Hz phase-locked mechanical oracle (exact FlashTac)
    oracle_force_w_25hz: np.ndarray        # (4, 3) float32 [N]
    oracle_torque_w_25hz: np.ndarray       # (4, 3) float32 [N*m]
    oracle_slip_ratio_25hz: np.ndarray     # (4,) float32 [0, 1]
    oracle_pressure_map_25hz: np.ndarray   # (4, H_full, W_full) float32 [Pa]

    # Track 3b: 250 Hz high-rate mechanical oracle ring buffer over the 10 substeps in one 40 ms tick
    oracle_force_w_250hz: np.ndarray       # (10, 4, 3) float32 [N]
    oracle_torque_w_250hz: np.ndarray      # (10, 4, 3) float32 [N*m]
    oracle_slip_ratio_250hz: np.ndarray    # (10, 4) float32 [0, 1]

    # Full-pad heightmap/RGB for diagnostic QA mosaics
    full_tactile_rgb: np.ndarray           # (4, 24, 32, 3) uint8
    full_tactile_depth: np.ndarray         # (4, 24, 32) float32 [m]


@dataclass
class ObservationPacket:
    """Complete timestamped robot observation delivered to policies & experts."""

    sim_time_s: float
    step_index: int
    # Proprioception (FR3 Duo: 7 left + 7 right arm joints, 2 left + 2 right coupled fingers)
    q_left: np.ndarray                     # (7,) float32 [rad]
    qd_left: np.ndarray                    # (7,) float32 [rad/s]
    q_right: np.ndarray                    # (7,) float32 [rad]
    qd_right: np.ndarray                   # (7,) float32 [rad/s]
    gripper_width_left_m: float            # scalar [m] in [g_min, g_max]
    gripper_width_right_m: float           # scalar [m] in [g_min, g_max]
    ee_pose_left_w: np.ndarray             # (7,) float32 [x, y, z, qx, qy, qz, qw] (TCP frame)
    ee_pose_right_w: np.ndarray            # (7,) float32 [x, y, z, qx, qy, qz, qw] (TCP frame)

    # Distinct non-tactile force modalities (NEVER conflated!)
    native_joint_torque_left_1khz: np.ndarray    # (40, 7) float32 [N*m] over 40 ms tick
    native_joint_torque_right_1khz: np.ndarray   # (40, 7) float32 [N*m] over 40 ms tick
    est_wrist_wrench_left_1khz: np.ndarray       # (40, 6) float32 [fx,fy,fz,tx,ty,tz]
    est_wrist_wrench_right_1khz: np.ndarray      # (40, 6) float32 [fx,fy,fz,tx,ty,tz]

    tactile: TactileBundle
    cameras: Optional[CameraFrameBundle] = None


@dataclass
class ActionPacket:
    """Unified FR3 Duo action command (joint-position targets + coupled gripper width)."""

    q_target_left: np.ndarray              # (7,) float32 [rad]
    q_target_right: np.ndarray             # (7,) float32 [rad]
    gripper_width_left_m: float            # coupled Franka Hand gap command [m]
    gripper_width_right_m: float           # coupled Franka Hand gap command [m]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VisibleStateProxy:
    """Strictly non-privileged, visually observable task geometry proxy for rule-based experts.

    CI Enforcement (`tests/test_g7_canary.py`):
      - Must contain ONLY plain numeric/mapping values (NO env/sim/model/state object references!).
      - Must NEVER expose occluded/latent parameters (e.g. hidden friction mu, hidden weights,
        occluded keyway orientation, or sub-surface nodule coordinates).
    """

    task_id: str
    difficulty: str
    visible_objects: Mapping[str, Mapping[str, Any]]
    workspace_bounds_xyz: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]


@dataclass
class EpisodeResult:
    """Deterministic benchmark episode output & verification telemetry."""

    task_id: str
    difficulty: str
    seed: int
    success: bool
    steps: int
    sim_time_s: float
    wall_time_s: float
    metrics: Dict[str, float]
    failure_reason: Optional[str] = None
    artifacts: Dict[str, str] = field(default_factory=dict)
