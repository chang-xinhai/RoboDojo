"""1280x720 Multi-Modal QA Visualizer following DepthCore Spectral_r Unmasked Standards.

Mandatory Visual Rules:
  - ALL depth maps use `Spectral_r` (near = blue, far = red), clamping out-of-range valid pixels
    to colorbar endpoints and blackening ONLY genuinely invalid depth (`<= 0`, `NaN`, `Inf`).
  - Displays: Head D435i RGB, Head Active-IR Stereo Depth (`Spectral_r`), Left/Right Wrist D405 RGB
    + Depth (`Spectral_r`), 4x GelSight Mini 25 FPS RGB / Heightmap / Marker-Flow, and live 250 Hz
    tactile force/torque + seating-error telemetry overlay!
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import imageio.v2 as imageio
import numpy as np

from ..core.contracts import ObservationPacket


def _build_spectral_r_lut() -> np.ndarray:
    """256x3 uint8 RGB LUT matching matplotlib `Spectral_r` (near=blue -> cyan -> yellow -> far=red)."""
    try:
        from matplotlib import colormaps

        cmap = colormaps["Spectral_r"]
        lut = (cmap(np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).astype(np.uint8)
        return lut
    except Exception:
        # Exact 11-stop ColorBrewer Spectral_r control points (near blue -> far red)
        stops = np.array(
            [
                [94, 79, 162],
                [50, 136, 189],
                [102, 194, 165],
                [171, 221, 164],
                [230, 245, 152],
                [255, 255, 191],
                [254, 224, 139],
                [253, 174, 97],
                [244, 109, 67],
                [213, 62, 79],
                [158, 1, 66],
            ],
            dtype=np.float32,
        )
        t = np.linspace(0.0, len(stops) - 1, 256)
        idx0 = np.floor(t).astype(np.int32)
        idx1 = np.minimum(idx0 + 1, len(stops) - 1)
        alpha = (t - idx0)[:, None]
        return np.clip((1.0 - alpha) * stops[idx0] + alpha * stops[idx1], 0, 255).astype(np.uint8)


_SPECTRAL_R_LUT = _build_spectral_r_lut()


def colorize_depth_spectral_r(
    depth_m: np.ndarray,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
) -> np.ndarray:
    """Render unmasked depth with `Spectral_r` (near=blue, far=red); blacken ONLY invalid (`<=0`/NaN/Inf)."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 1e-4)
    if not np.any(valid):
        return np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
    lo = float(np.percentile(d[valid], 2.0)) if z_min is None else float(z_min)
    hi = float(np.percentile(d[valid], 98.0)) if z_max is None else float(z_max)
    if hi <= lo + 1e-5:
        hi = lo + 0.1
    norm = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    idx = np.clip((norm * 255.0).astype(np.int32), 0, 255)
    rgb = _SPECTRAL_R_LUT[idx]
    rgb[~valid] = 0
    return rgb


def _fit_panel(img: np.ndarray, w: int, h: int, title: str) -> np.ndarray:
    if img is None:
        panel = np.full((h, w, 3), 24, dtype=np.uint8)
    else:
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        panel = cv2.resize(img[..., :3], (w, h), interpolation=cv2.INTER_LINEAR)
    # Dark translucent header bar
    panel[:24, :] = (panel[:24, :].astype(np.float32) * 0.35 + 12.0).astype(np.uint8)
    cv2.putText(panel, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
    return panel


def _render_tactile_strip(obs: ObservationPacket, w: int, h: int) -> np.ndarray:
    """Render 4 GelSight Mini pads (RGB + depth + marker shear arrows) across width `w`."""
    strip = np.full((h, w, 3), 18, dtype=np.uint8)
    pad_names = ["L-Pad1 (Mini 25FPS)", "L-Pad2 (Mini 25FPS)", "R-Pad1 (Mini 25FPS)", "R-Pad2 (Mini 25FPS)"]
    pw = w // 4
    sub_h = (h - 26) // 2
    for p in range(4):
        x0 = p * pw
        rgb_p = obs.tactile.full_tactile_rgb[p]
        dep_p = obs.tactile.full_tactile_depth[p]
        flow_p = obs.tactile.marker_flow_fov[p]
        if float(dep_p.max()) > 1e-5:
            # Convert tactile indentation depth to camera-to-surface distance so deepest contact = near (blue)
            # and undeformed gel background = far (red), matching Spectral_r DepthCore standard!
            z_cam = np.clip(0.0010 - dep_p, 1e-5, 0.0010)
            dep_rgb = colorize_depth_spectral_r(z_cam, z_min=0.0, z_max=0.0010)
        else:
            dep_rgb = np.full((dep_p.shape[0], dep_p.shape[1], 3), (26, 34, 52), dtype=np.uint8)

        # Draw FOV rectangle & real GelSight Mini optical marker-dot shear vectors inside the 18.6x14.3 mm FOV
        rgb_vis = cv2.resize(rgb_p, (pw - 4, sub_h - 2), interpolation=cv2.INTER_NEAREST)
        dep_vis = cv2.resize(dep_rgb, (pw - 4, sub_h - 2), interpolation=cv2.INTER_NEAREST)

        fh, fw = rgb_vis.shape[:2]
        bx0, bx1 = int(fw * 0.13), int(fw * 0.87)
        by0, by1 = int(fh * 0.155), int(fh * 0.845)
        gh, gw = flow_p.shape[:2]
        for gy in range(1, gh, 3):
            for gx in range(2, gw, 4):
                px = int(bx0 + (gx + 0.5) * (bx1 - bx0) / gw)
                py = int(by0 + (gy + 0.5) * (by1 - by0) / gh)
                cv2.circle(rgb_vis, (px, py), 1, (45, 50, 58), -1)
                dx_m = float(flow_p[gy, gx, 0])
                dy_m = float(flow_p[gy, gx, 1])
                mag = float(np.hypot(dx_m, dy_m))
                if mag > 1e-5:
                    # 24 px per 1 mm tangential gel shear
                    ex = int(np.clip(px + dx_m * 24000.0, bx0 + 2, bx1 - 2))
                    ey = int(np.clip(py + dy_m * 24000.0, by0 + 2, by1 - 2))
                    cv2.arrowedLine(rgb_vis, (px, py), (ex, ey), (90, 245, 210), 1, tipLength=0.35)

        # Overlay FOV border (73.7% x 68.9% center box)
        cv2.rectangle(rgb_vis, (bx0, by0), (bx1, by1), (255, 220, 80), 1)
        cv2.rectangle(dep_vis, (bx0, by0), (bx1, by1), (130, 175, 220), 1)

        strip[24 : 24 + sub_h - 2, x0 + 2 : x0 + pw - 2] = rgb_vis
        strip[24 + sub_h : 24 + 2 * sub_h - 2, x0 + 2 : x0 + pw - 2] = dep_vis

        f_n = float(np.linalg.norm(obs.tactile.oracle_force_w_25hz[p]))
        max_d = float(dep_p.max() * 1e3)
        cv2.putText(
            strip,
            f"{pad_names[p]} | F={f_n:.2f}N d={max_d:.2f}mm",
            (x0 + 6, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (220, 235, 250),
            1,
            cv2.LINE_AA,
        )
    return strip


def compose_qa_frame_1280x720(
    obs: ObservationPacket,
    status_lines: Sequence[str],
    force_history: Sequence[float],
) -> np.ndarray:
    """Compose a crisp 1280x720 multi-modal QA mosaic frame."""
    canvas = np.full((720, 1280, 3), 14, dtype=np.uint8)
    cams = obs.cameras

    # Row 1 (y: 0..260): Head D435i RGB (426x260) | Head Active-IR Depth Spectral_r (426x260) | Telemetry + Force Trace (428x260)
    head_rgb = cams.head_rgb if cams is not None else None
    head_depth = None
    if cams is not None:
        d_src = cams.head_depth_sgm if cams.head_depth_sgm is not None else cams.head_depth_gt
        if d_src is not None:
            head_depth = colorize_depth_spectral_r(d_src, z_min=0.25, z_max=1.35)
    canvas[0:260, 0:426] = _fit_panel(head_rgb, 426, 260, "Head D435i RGB (OV2740 848x480)")
    canvas[0:260, 426:852] = _fit_panel(head_depth, 426, 260, "Head D435i Stereo Depth (Spectral_r, unmasked)")

    # Right telemetry panel (428x260)
    tel = np.full((260, 428, 3), 20, dtype=np.uint8)
    cv2.putText(tel, "RoboExact G7 Canary Telemetry (1kHz / 25FPS)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 210, 255), 1, cv2.LINE_AA)
    for i, line in enumerate(status_lines[:7]):
        cv2.putText(tel, line, (10, 44 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 236, 242), 1, cv2.LINE_AA)
    # Mini 250 Hz force sparkline
    gx0, gy0, gw, gh = 14, 190, 400, 58
    cv2.rectangle(tel, (gx0, gy0), (gx0 + gw, gy0 + gh), (65, 75, 90), 1)
    if len(force_history) >= 2:
        vals = np.asarray(force_history[-120:], dtype=np.float32)
        fmax = max(5.0, float(vals.max()) * 1.15)
        xs = np.linspace(gx0 + 2, gx0 + gw - 2, len(vals)).astype(np.int32)
        ys = (gy0 + gh - 3 - np.clip(vals / fmax, 0.0, 1.0) * (gh - 6)).astype(np.int32)
        pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
        cv2.polylines(tel, [pts], False, (80, 230, 180), 2, cv2.LINE_AA)
        cv2.putText(tel, f"Max |F|={vals.max():.2f}N", (gx0 + 6, gy0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 240, 210), 1)
    canvas[0:260, 852:1280] = tel

    # Row 2 (y: 260..480): Left Wrist D405 RGB & Depth | Right Wrist D405 RGB & Depth (4 x 320x220)
    lw_rgb = cams.left_wrist_rgb_left if cams is not None else None
    rw_rgb = cams.right_wrist_rgb_left if cams is not None else None
    lw_d = None
    rw_d = None
    if cams is not None:
        ld = cams.left_wrist_depth_sgm if cams.left_wrist_depth_sgm is not None else cams.left_wrist_depth_gt
        rd = cams.right_wrist_depth_sgm if cams.right_wrist_depth_sgm is not None else cams.right_wrist_depth_gt
        if ld is not None:
            lw_d = colorize_depth_spectral_r(ld, z_min=0.07, z_max=0.45)
        if rd is not None:
            rw_d = colorize_depth_spectral_r(rd, z_min=0.07, z_max=0.45)

    canvas[260:480, 0:320] = _fit_panel(lw_rgb, 320, 220, "Left Wrist D405 RGB (848x480)")
    canvas[260:480, 320:640] = _fit_panel(lw_d, 320, 220, "Left Wrist D405 Depth (Spectral_r)")
    canvas[260:480, 640:960] = _fit_panel(rw_rgb, 320, 220, "Right Wrist D405 RGB (848x480)")
    canvas[260:480, 960:1280] = _fit_panel(rw_d, 320, 220, "Right Wrist D405 Depth (Spectral_r)")

    # Row 3 (y: 480..720): 4x GelSight Mini 4.25 mm RGB + Depth + FOV box
    canvas[480:720, 0:1280] = _render_tactile_strip(obs, 1280, 240)
    return canvas


class QAVideoRecorder:
    """Streams 1280x720 MP4 QA mosaics and saves keyframe PNGs."""

    def __init__(self, out_mp4: str | Path, fps: int = 25) -> None:
        self.out_mp4 = Path(out_mp4)
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self._frames: List[np.ndarray] = []

    def add_frame(self, frame_rgb: np.ndarray) -> None:
        self._frames.append(np.ascontiguousarray(frame_rgb, dtype=np.uint8))

    def save(self, keyframes_dir: Optional[str | Path] = None) -> Dict[str, str]:
        artifacts: Dict[str, str] = {}
        if not self._frames:
            return artifacts
        with imageio.get_writer(str(self.out_mp4), fps=self.fps, codec="libx264", quality=8) as w:
            for fr in self._frames:
                w.append_data(fr)
        artifacts["qa_video_mp4"] = str(self.out_mp4)
        if keyframes_dir is not None:
            kd = Path(keyframes_dir)
            kd.mkdir(parents=True, exist_ok=True)
            n = len(self._frames)
            picks = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
            for idx in picks:
                fp = kd / f"keyframe_{idx:04d}.png"
                imageio.imwrite(str(fp), self._frames[idx])
            artifacts["keyframes_dir"] = str(kd)
        return artifacts
