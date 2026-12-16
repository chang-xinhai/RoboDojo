#!/usr/bin/env python3
"""Render studio-grade side-by-side SUCCESS vs FAIL MP4 showcase videos from RoboExact HDF5 episodes.

Reads two lossless `.hdf5` recordings (`--fail-hdf5` and `--success-hdf5`) and composes a crisp
1920x1080 H.264 MP4 demonstrating in ~10 seconds:
  - 1-sentence VLA Language Prompt & Quadrant badge in a minimalist top bar
  - Left column: FAIL (Vision-Only / Open-Loop / Unbraced / Unkeyed)
  - Right column: SUCCESS (RoboExact Closed-Loop Tactile + Bimanual Control)
  - Each column shows: Primary Camera (Head D435i RGB or Studio 3/4 Overview), Active Wrist D405
    close-up inset, Active GelSight Mini 3-LED RGB + Spectral_r Depth (near=blue), and live
    physical telemetry + outcome banner (with a 2.0 s freeze-frame on the climax!).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import zoom

from scripts.replay_hdf5_rerun import colorize_tactile_depth_spectral_r


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        p = Path(path)
        if p.is_file():
            try:
                idx = 1 if (bold and path.endswith(".ttc")) else 0
                return ImageFont.truetype(str(p), size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _load_mono(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        p = Path(path)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return _load_font(size, bold=False)


class _EpisodeReader:
    def __init__(self, path: Path, primary_cam: str, wrist_cam: str, tactile_pad: Optional[int]) -> None:
        self.path = path
        self.f = h5py.File(str(path), "r")
        self.T = int(self.f["timestamps/step_index"].shape[0])
        self.task_id = str(self.f.attrs.get("task_id", "roboexact"))
        self.difficulty = str(self.f.attrs.get("difficulty", "L3"))
        self.success = bool(self.f.attrs.get("success", False))
        self.phases = [
            bytes(p).split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
            for p in self.f["actions/phase"][:]
        ]
        self.f_oracle = self.f["observations/tactile/track3a_oracle_force_w_25hz"][:]
        self.tac_depth_all = self.f["observations/tactile/track1_depth_fov_m"][:]
        self.pad_max_depth_mm = [
            max(0.65, min(2.0, float(np.nanmax(self.tac_depth_all[:, i])) * 1000.0 * 1.12))
            for i in range(4)
        ]

        # Resolve camera keys
        cam_map = {
            "overview": "qa_spectator/overview_rgb",
            "head": "observations/cameras/head_d435i/rgb",
            "left_wrist": "observations/cameras/left_wrist_d405/rgb_left",
            "right_wrist": "observations/cameras/right_wrist_d405/rgb_left",
        }
        self.primary_key = cam_map.get(primary_cam, "observations/cameras/head_d435i/rgb")
        if self.primary_key not in self.f:
            self.primary_key = "observations/cameras/head_d435i/rgb"
        self.wrist_mode = wrist_cam
        self.left_wrist_key = (
            "observations/cameras/left_wrist_d405/rgb_left"
            if "observations/cameras/left_wrist_d405/rgb_left" in self.f
            else self.primary_key
        )
        self.right_wrist_key = (
            "observations/cameras/right_wrist_d405/rgb_left"
            if "observations/cameras/right_wrist_d405/rgb_left" in self.f
            else self.left_wrist_key
        )
        self.wrist_key = cam_map.get(wrist_cam, self.right_wrist_key)
        if self.wrist_key not in self.f:
            self.wrist_key = self.left_wrist_key
        self.overview_key = "qa_spectator/overview_rgb" if "qa_spectator/overview_rgb" in self.f else self.primary_key
        self.head_key = "observations/cameras/head_d435i/rgb" if "observations/cameras/head_d435i/rgb" in self.f else self.primary_key

        # Auto-pick active tactile pad if not forced
        self.forced_pad = int(tactile_pad) if tactile_pad is not None else None
        if tactile_pad is not None:
            self.pad_idx = int(tactile_pad)
        else:
            peaks = [float(np.nanmax(self.tac_depth_all[:, i])) for i in range(4)]
            self.pad_idx = int(np.argmax(peaks))

        # Load numeric eval metrics
        self.metrics: Dict[str, np.ndarray] = {}
        if "eval" in self.f:
            for k, ds in self.f["eval"].items():
                if k in ("tracked_body_poses", "success") or ds.ndim != 1:
                    continue
                if np.issubdtype(ds.dtype, np.number):
                    self.metrics[k] = ds[:]

    def frame_data(self, idx: int, pad_override: Optional[int] = None) -> Dict[str, object]:
        t = int(np.clip(idx, 0, self.T - 1))
        phase = self.phases[t]
        prim = self.f[self.primary_key][t]
        if self.wrist_mode == "auto":
            use_left = phase.startswith("L_")
            wrist = self.f[self.left_wrist_key if use_left else self.right_wrist_key][t]
            wrist_label = "Left Wrist D405 (Raw RGB)" if use_left else "Right Wrist D405 (Raw RGB)"
        else:
            wrist = self.f[self.wrist_key][t]
            wrist_label = (
                "Left Wrist D405 (Raw RGB)" if self.wrist_mode == "left_wrist" else "Right Wrist D405 (Raw RGB)"
            )
        pip_key = self.overview_key if self.primary_key != self.overview_key else self.head_key
        pip_label = "Studio Overview" if self.primary_key != self.overview_key else "Head D435i RGB"
        ov = self.f[pip_key][t]
        # Dynamically show whichever pad has strongest tactile indentation (or override / force fallback)
        f_norms = np.linalg.norm(self.f_oracle[t], axis=-1)
        d_peaks = np.nanmax(self.tac_depth_all[t], axis=(1, 2))
        if pad_override is not None:
            p_now = int(pad_override)
        elif self.forced_pad is not None:
            p_now = self.forced_pad
        elif float(d_peaks.max()) > 8e-5:
            p_now = int(np.argmax(d_peaks))
        elif float(f_norms.max()) > 0.35:
            p_now = int(np.argmax(f_norms))
        else:
            p_now = self.pad_idx
        tac_rgb = self.f["observations/tactile/track1_rgb_fov"][t, p_now]
        tac_dep = self.tac_depth_all[t, p_now]
        H_o, W_o = tac_rgb.shape[0], tac_rgb.shape[1]
        dep_rgb = colorize_tactile_depth_spectral_r(
            tac_dep, vmax_mm=self.pad_max_depth_mm[p_now], out_hw=(H_o, W_o)
        )
        m_now = {k: float(v[t]) for k, v in self.metrics.items()}
        pad_labels = ("L-Pad In", "L-Pad Out", "R-Pad In", "R-Pad Out")
        return {
            "primary": prim,
            "wrist": wrist,
            "wrist_label": wrist_label,
            "overview": ov,
            "pip_label": pip_label,
            "tac_rgb": tac_rgb,
            "tac_dep": dep_rgb,
            "pad_label": f"{pad_labels[p_now]} ({float(f_norms[p_now]):.1f} N)",
            "pad_depth_mm": float(d_peaks[p_now]) * 1000.0,
            "phase": phase,
            "metrics": m_now,
            "t": t,
            "T": self.T,
        }

    def close(self) -> None:
        self.f.close()


def _fit_img(arr: np.ndarray, size: Tuple[int, int]) -> Image.Image:
    im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    return im.resize(size, Image.Resampling.LANCZOS)


def _format_metrics(metrics: Dict[str, float], keys: Optional[List[str]]) -> str:
    chosen = keys if keys else list(metrics.keys())[:4]
    parts = []
    for k in chosen:
        if k in metrics:
            v = metrics[k]
            short_k = (
                k.replace("min_housing_vial_gap_mm", "vial_gap_mm")
                .replace("peak_pull_force_n", "peak_pull_N")
                .replace("latch_travel_mm", "travel_mm")
                .replace("peak_wedge_seat_n", "wedge_N")
                .replace("pull_out_disp_mm", "pull_disp_mm")
                .replace("tenon_slide_y_mm", "slide_y_mm")
                .replace("peak_brake_force_n", "brake_N")
                .replace("bolt_pos_err_mm", "bolt_err_mm")
                .replace("bolt_x_loc_mm", "bolt_x_mm")
            )
            parts.append(f"{short_k}={v:.2f}")
    return " | ".join(parts)


def render_split_showcase(
    *,
    fail_hdf5: Path,
    success_hdf5: Path,
    out_mp4: Path,
    title: str,
    quadrant: str,
    prompt: str,
    fail_label: str = "FAIL · Vision / Open-Loop Baseline",
    success_label: str = "SUCCESS · RoboExact Closed-Loop Tactile",
    fail_verdict: str = "FAILED",
    success_verdict: str = "PASSED",
    primary_cam: str = "head",
    wrist_cam: str = "right_wrist",
    tactile_pad: Optional[int] = None,
    metric_keys: Optional[List[str]] = None,
    fps: int = 25,
    speedup: float = 1.0,
    hold_end_s: float = 2.0,
    highlight_phase: Optional[str] = None,
    highlight_hold_s: float = 0.85,
    highlight_pad: Optional[int] = None,
) -> Path:
    W, H = 1920, 1080
    bg = (14, 18, 25)
    card = (22, 28, 39)
    border = (44, 54, 72)
    text_hi = (242, 246, 252)
    text_lo = (162, 174, 194)
    col_fail = (214, 69, 69)
    col_ok = (46, 174, 114)
    col_quad = (78, 136, 214)

    f_title = _load_font(28, bold=True)
    f_badge = _load_font(17, bold=True)
    f_prompt = _load_font(20, bold=False)
    f_col = _load_font(21, bold=True)
    f_sub = _load_font(15, bold=True)
    f_mono = _load_mono(14)
    f_verdict = _load_font(22, bold=True)

    ep_fail = _EpisodeReader(fail_hdf5, primary_cam, wrist_cam, tactile_pad)
    ep_ok = _EpisodeReader(success_hdf5, primary_cam, wrist_cam, tactile_pad)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        max_T = max(ep_fail.T, ep_ok.T)
        step_inc = max(1, int(round(speedup)))
        # Optional brief holds on peak tactile read ticks of a chosen phase (e.g. L_PROBE_READ)
        highlight_ticks: Dict[int, int] = {}
        if highlight_phase:
            seg_start: Optional[int] = None
            seg_idx = 0
            for ti in range(ep_ok.T + 1):
                in_ph = ti < ep_ok.T and ep_ok.phases[ti] == highlight_phase
                if in_ph and seg_start is None:
                    seg_start = ti
                elif not in_ph and seg_start is not None:
                    seg_idx += 1
                    pad_sel = highlight_pad if highlight_pad is not None else slice(None)
                    sub_d = np.nanmax(ep_ok.tac_depth_all[seg_start:ti, pad_sel], axis=tuple(range(1, ep_ok.tac_depth_all[seg_start:ti, pad_sel].ndim)))
                    t_pk = seg_start + int(np.argmax(sub_d))
                    highlight_ticks[t_pk] = seg_idx
                    seg_start = None

        base_ticks = sorted(set(list(range(0, max_T, step_inc)) + [max_T - 1] + list(highlight_ticks.keys())))
        hl_frames = max(1, int(round(highlight_hold_s * fps)))
        timeline: List[Tuple[int, bool, int]] = []  # (t_global, is_highlight_hold, probe_num)
        for tg in base_ticks:
            if tg in highlight_ticks:
                for _ in range(hl_frames):
                    timeline.append((tg, True, highlight_ticks[tg]))
            else:
                timeline.append((tg, False, 0))
        end_hold_start = len(timeline) - 1
        hold_frames = int(round(hold_end_s * fps))
        timeline.extend([(max_T - 1, False, 0)] * hold_frames)

        # Resolve optional {metric_key} format placeholders directly against terminal HDF5 metrics
        fail_term_m = ep_fail.frame_data(ep_fail.T - 1)["metrics"]
        ok_term_m = ep_ok.frame_data(ep_ok.T - 1)["metrics"]
        resolved_fail_verdict = fail_verdict.format(**fail_term_m) if "{" in fail_verdict else fail_verdict
        resolved_ok_verdict = success_verdict.format(**ok_term_m) if "{" in success_verdict else success_verdict
        playback_tag = "1x real-time" if step_inc == 1 else f"{step_inc}x playback"

        for k_idx, (t_global, is_hl, probe_num) in enumerate(timeline):
            canvas = Image.new("RGB", (W, H), bg)
            draw = ImageDraw.Draw(canvas)

            # Minimalist top header (height 102 px)
            draw.rectangle([0, 0, W, 102], fill=(18, 23, 33))
            draw.line([0, 102, W, 102], fill=border, width=2)
            # Quadrant pill
            draw.rounded_rectangle([28, 16, 178, 46], radius=6, fill=col_quad)
            draw.text((42, 22), quadrant, fill=text_hi, font=f_badge)
            draw.text((196, 14), title, fill=text_hi, font=f_title)
            draw.text((28, 60), f'Prompt: "{prompt}"', fill=text_lo, font=f_prompt)

            # Right-aligned simulation clock & explicit playback speed
            t_sec = min(t_global, max_T - 1) / 25.0
            if is_hl:
                clock_txt = f"Sim {t_sec:05.2f} s  |  Tactile Read #{probe_num} Hold ({highlight_hold_s:.2f}s)"
                clock_col = (245, 196, 82)
            else:
                clock_txt = f"Sim {t_sec:05.2f} s  |  Sim 25 Hz · {playback_tag}"
                clock_col = text_lo
            clock_w = int(draw.textlength(clock_txt, font=f_mono))
            draw.text((W - 28 - clock_w, 22), clock_txt, fill=clock_col, font=f_mono)

            is_end_hold = k_idx >= end_hold_start

            for col_i, (ep, header_txt, accent, verdict_txt) in enumerate(
                [
                    (ep_fail, fail_label, col_fail, resolved_fail_verdict),
                    (ep_ok, success_label, col_ok, resolved_ok_verdict),
                ]
            ):
                x0 = 24 if col_i == 0 else 972
                col_w = 924
                y0 = 118

                # Column card container
                draw.rounded_rectangle([x0, y0, x0 + col_w, H - 18], radius=12, fill=card, outline=border, width=2)
                # Column header pill bar
                draw.rounded_rectangle([x0 + 14, y0 + 12, x0 + col_w - 14, y0 + 50], radius=8, fill=(28, 36, 49))
                draw.rounded_rectangle([x0 + 14, y0 + 12, x0 + 24, y0 + 50], radius=4, fill=accent)
                draw.text((x0 + 38, y0 + 19), header_txt, fill=text_hi, font=f_col)

                pad_ov = highlight_pad if (is_hl and col_i == 1 and highlight_pad is not None) else None
                fd = ep.frame_data(t_global, pad_override=pad_ov)
                # Primary view (Head or Overview): 896 x 504 (16:9!)
                prim_im = _fit_img(fd["primary"], (896, 504))
                px, py = x0 + 14, y0 + 62
                canvas.paste(prim_im, (px, py))
                draw.rectangle([px, py, px + 896, py + 504], outline=border, width=1)

                # Corner PiP: Studio Overview (when primary=head) or Head D435i RGB (when primary=overview)
                if ep.primary_key != ep.overview_key or ep.primary_key != ep.head_key:
                    pip_im = _fit_img(fd["overview"], (260, 146))
                    canvas.paste(pip_im, (px + 12, py + 12))
                    draw.rectangle([px + 12, py + 12, px + 272, py + 158], outline=(210, 220, 235), width=2)
                    draw.rectangle([px + 12, py + 12, px + 152, py + 32], fill=(14, 18, 25))
                    draw.text((px + 18, py + 14), str(fd["pip_label"]), fill=text_hi, font=f_sub)

                # Phase pill bottom-left of primary
                draw.rounded_rectangle([px + 12, py + 462, px + 360, py + 494], radius=6, fill=(14, 18, 25))
                draw.text((px + 22, py + 469), f"Phase: {fd['phase']}", fill=text_hi, font=f_mono)

                # Verdict stamp at climax (auto-sized pill so text never overflows!)
                if is_end_hold or t_global >= ep.T - 1:
                    tw_v = int(draw.textlength(verdict_txt, font=f_verdict))
                    bw = max(210, tw_v + 36)
                    draw.rounded_rectangle(
                        [px + 896 - bw - 16, py + 16, px + 896 - 16, py + 58], radius=8, fill=accent
                    )
                    draw.text((px + 896 - bw - 16 + 18, py + 25), verdict_txt, fill=text_hi, font=f_verdict)

                # Bottom strip inside column: Active Wrist D405 (420x236) + GelSight Mini RGB (228x171) + Depth (228x171)
                by = py + 516
                wrist_im = _fit_img(fd["wrist"], (416, 234))
                canvas.paste(wrist_im, (px, by))
                draw.rectangle([px, by, px + 416, by + 234], outline=border, width=1)
                draw.rectangle([px, by, px + 216, by + 24], fill=(14, 18, 25))
                draw.text((px + 8, by + 3), str(fd["wrist_label"]), fill=text_hi, font=f_sub)

                # Tactile block (right of wrist)
                tx = px + 428
                tw, th = 228, 171
                tac_rgb_im = _fit_img(fd["tac_rgb"], (tw, th))
                tac_dep_im = _fit_img(fd["tac_dep"], (tw, th))
                canvas.paste(tac_rgb_im, (tx, by + 28))
                canvas.paste(tac_dep_im, (tx + tw + 12, by + 28))
                tac_border = (245, 196, 82) if (is_hl and col_i == 1) else border
                tac_bw = 3 if (is_hl and col_i == 1) else 1
                draw.rectangle([tx, by + 28, tx + tw, by + 28 + th], outline=tac_border, width=tac_bw)
                draw.rectangle([tx + tw + 12, by + 28, tx + 2 * tw + 12, by + 28 + th], outline=tac_border, width=tac_bw)
                draw.text(
                    (tx, by + 4),
                    f"GelSight · {fd['pad_label']}",
                    fill=(245, 196, 82) if (is_hl and col_i == 1) else text_hi,
                    font=f_sub,
                )
                draw.text(
                    (tx + tw + 12, by + 4),
                    f"Depth ({fd['pad_depth_mm']:.2f}mm · Spectral_r)",
                    fill=(245, 196, 82) if (is_hl and col_i == 1) else text_lo,
                    font=f_sub,
                )
                draw.text(
                    (tx, by + 208),
                    f"Step {fd['t']:03d}/{fd['T']-1:03d}  |  Outcome: {'SUCCESS' if ep.success else 'FAIL'}",
                    fill=accent,
                    font=f_mono,
                )

                # Telemetry footer bar (clean compact bar + progress rail)
                fy = by + 246
                draw.rounded_rectangle([px, fy, px + 896, fy + 64], radius=6, fill=(14, 18, 25))
                m_str = _format_metrics(fd["metrics"], metric_keys)
                draw.text((px + 14, fy + 22), m_str, fill=text_hi, font=f_mono)
                # Subtle timeline progress bar along bottom edge of card
                prog = float(fd["t"]) / max(1.0, float(fd["T"] - 1))
                draw.rounded_rectangle([px, fy + 74, px + 896, fy + 84], radius=4, fill=(32, 40, 54))
                draw.rounded_rectangle([px, fy + 74, px + max(12, int(896 * prog)), fy + 84], radius=4, fill=accent)

            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        ep_fail.close()
        ep_ok.close()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {err[-600:]}")

    print(f"[Showcase MP4] Rendered -> {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)")
    return out_mp4


def main() -> int:
    ap = argparse.ArgumentParser(description="Render side-by-side FAIL vs SUCCESS MP4 showcase video.")
    ap.add_argument("--fail-hdf5", required=True)
    ap.add_argument("--success-hdf5", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--quadrant", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--fail-label", default="FAIL · Vision / Open-Loop Baseline")
    ap.add_argument("--success-label", default="SUCCESS · RoboExact Closed-Loop Tactile")
    ap.add_argument("--fail-verdict", default="FAILED")
    ap.add_argument("--success-verdict", default="PASSED")
    ap.add_argument("--primary-cam", default="head", choices=["head", "overview"])
    ap.add_argument("--wrist-cam", default="right_wrist", choices=["left_wrist", "right_wrist", "auto"])
    ap.add_argument("--tactile-pad", type=int, default=None)
    ap.add_argument("--metric-keys", nargs="*", default=None)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--hold-end-s", type=float, default=2.0)
    ap.add_argument("--highlight-phase", default=None)
    ap.add_argument("--highlight-hold-s", type=float, default=0.85)
    ap.add_argument("--highlight-pad", type=int, default=None)
    args = ap.parse_args()

    render_split_showcase(
        fail_hdf5=Path(args.fail_hdf5).resolve(),
        success_hdf5=Path(args.success_hdf5).resolve(),
        out_mp4=Path(args.out_mp4).resolve(),
        title=args.title,
        quadrant=args.quadrant,
        prompt=args.prompt,
        fail_label=args.fail_label,
        success_label=args.success_label,
        fail_verdict=args.fail_verdict,
        success_verdict=args.success_verdict,
        primary_cam=args.primary_cam,
        wrist_cam=args.wrist_cam,
        tactile_pad=args.tactile_pad,
        metric_keys=args.metric_keys,
        speedup=args.speedup,
        hold_end_s=args.hold_end_s,
        highlight_phase=args.highlight_phase,
        highlight_hold_s=args.highlight_hold_s,
        highlight_pad=args.highlight_pad,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
