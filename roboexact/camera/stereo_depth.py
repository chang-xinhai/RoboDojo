"""Hardware-faithful Stereo Depth Pipeline (Census-SGM + D435i `align_to_color`).

Explicitly separates:
  (a) Hardware D4 / Census-SGM stereo depth computed from rectified stereo pairs (IR L/R or D405 RGB L/R);
  (b) Learned stereo depth hook (FoundationStereo);
  (c) Ground-truth depth (diagnostic upper bound ONLY).

DepthCore Validity & No-Mask Rule:
  - Keep the COMPLETE unmasked left-view depth by default!
  - Invalidate ONLY genuinely non-finite / invalid disparity-to-depth pixels (`<= 0`, `NaN`, `Inf`).
"""

from __future__ import annotations

import cv2
import numpy as np

from .rig_specs import PinholeIntrinsics


def compute_sgm_stereo_depth(
    left_img: np.ndarray,
    right_img: np.ndarray,
    fx_px: float,
    baseline_m: float,
    min_z_m: float,
    max_z_m: float,
    num_disparities: int = 128,
    block_size: int = 7,
) -> np.ndarray:
    """Compute realistic RealSense D4-style Semi-Global Block Matching stereo depth [m]."""
    left_g = cv2.cvtColor(left_img, cv2.COLOR_RGB2GRAY) if left_img.ndim == 3 else left_img
    right_g = cv2.cvtColor(right_img, cv2.COLOR_RGB2GRAY) if right_img.ndim == 3 else right_img
    left_u8 = np.ascontiguousarray(left_g, dtype=np.uint8)
    right_u8 = np.ascontiguousarray(right_g, dtype=np.uint8)

    # Round num_disparities up to a multiple of 16
    ndisp = max(16, int(np.ceil(num_disparities / 16.0)) * 16)
    bs = int(block_size) if int(block_size) % 2 == 1 else int(block_size) + 1
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=ndisp,
        blockSize=bs,
        P1=8 * bs * bs,
        P2=32 * bs * bs,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=64,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp_fixed = matcher.compute(left_u8, right_u8).astype(np.float32) / 16.0
    depth = np.zeros_like(disp_fixed, dtype=np.float32)
    valid = np.isfinite(disp_fixed) & (disp_fixed > 0.5)
    depth[valid] = (float(fx_px) * float(baseline_m)) / disp_fixed[valid]
    # Keep unmasked finite left-view depth; clamp invalid non-physical extremes cleanly
    invalid_formula = (~np.isfinite(depth)) | (depth <= 0.0) | (depth > max_z_m * 4.0)
    depth[invalid_formula] = 0.0
    return depth


def align_depth_ir_to_color(
    depth_ir: np.ndarray,
    ir_intrinsics: PinholeIntrinsics,
    rgb_intrinsics: PinholeIntrinsics,
    rgb_offset_x_m: float = 0.015,
) -> np.ndarray:
    """Reproject D435i OV9282 IR-left depth into the OV2740 color camera frame (`align_to_color`)."""
    H_ir, W_ir = depth_ir.shape
    H_rgb, W_rgb = rgb_intrinsics.height, rgb_intrinsics.width
    u_ir, v_ir = np.meshgrid(np.arange(W_ir, dtype=np.float32), np.arange(H_ir, dtype=np.float32))
    z = depth_ir.astype(np.float32)
    valid = np.isfinite(z) & (z > 0.01)

    x_ir = (u_ir[valid] - ir_intrinsics.cx) * z[valid] / ir_intrinsics.fx
    y_ir = (v_ir[valid] - ir_intrinsics.cy) * z[valid] / ir_intrinsics.fy
    z_v = z[valid]

    # Transform IR-left -> RGB optical frame (horizontal offset +15 mm).
    # RealSense `rs2::align` projects each wider-FOV IR pixel onto a 2x2 z-buffered quad in the narrower RGB frame
    # (fx_rgb/fx_ir ≈ 1.44), avoiding single-pixel subsampling holes while preserving sharp depth edges.
    x_rgb = x_ir - float(rgb_offset_x_m)
    u0 = np.floor(x_rgb * rgb_intrinsics.fx / z_v + rgb_intrinsics.cx).astype(np.int32)
    v0 = np.floor(y_ir * rgb_intrinsics.fy / z_v + rgb_intrinsics.cy).astype(np.int32)

    aligned = np.full((H_rgb, W_rgb), np.inf, dtype=np.float32)
    for dv in (0, 1):
        vv = v0 + dv
        mv = (vv >= 0) & (vv < H_rgb)
        for du in (0, 1):
            uu = u0 + du
            m = mv & (uu >= 0) & (uu < W_rgb)
            np.minimum.at(aligned, (vv[m], uu[m]), z_v[m])
    aligned[~np.isfinite(aligned)] = 0.0
    return aligned
