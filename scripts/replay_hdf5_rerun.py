#!/usr/bin/env python3
"""Reproducible HDF5 -> Rerun (`.rrd`) Bimanual Multi-Modal Replay & Blueprint Recorder for RoboExact.

Supports ALL RoboExact tasks (G7, F1, G1, F5, C4, and future Pilot-8/Core-16/Full-32 tasks):
  - Strictly 7 raw commercial cameras (Head D435i RGB/IR-L/IR-R + Dual Wrist D405 RGB-L/R, NO SGBM)
  - Optional non-policy QA 3/4 studio overview camera (`qa_spectator/overview_rgb`)
  - ALL 4 GelSight Mini 4.25 mm pads (Left-In, Left-Out, Right-In, Right-Out) with high-res
    240x180 3-LED optical RGB + 7x9 displaced markers + Shear Arrows + Spectral_r depth (near=blue)
  - 3D Bimanual Workspace (Left & Right TCP trails + all tracked dynamic workpieces)
  - Dynamic live time-series for bilateral tactile forces, gripper widths, slip, and all `eval/*` metrics.
"""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import zoom


def _build_spectral_r_lut() -> np.ndarray:
    """256-entry RGB uint8 LUT matching matplotlib `Spectral_r` (near = blue, far = red)."""
    stops = np.array(
        [
            [0.00, 94, 79, 162],
            [0.12, 50, 136, 189],
            [0.25, 102, 194, 165],
            [0.38, 171, 221, 164],
            [0.50, 230, 245, 152],
            [0.62, 254, 224, 139],
            [0.75, 253, 174, 97],
            [0.88, 244, 109, 67],
            [1.00, 158, 1, 66],
        ],
        dtype=np.float64,
    )
    t = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.rint(np.interp(t, stops[:, 0], stops[:, c + 1])), 0, 255).astype(np.uint8)
    return lut


_SPECTRAL_R_LUT = _build_spectral_r_lut()


def colorize_tactile_depth_spectral_r(
    depth_m: np.ndarray,
    vmax_mm: float = 0.70,
    out_hw: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Colorize unmasked GelSight Mini camera-to-surface depth with `Spectral_r` (near blue, far red)."""
    d_raw = np.asarray(depth_m, dtype=np.float32)
    if out_hw is not None and (d_raw.shape[0] != out_hw[0] or d_raw.shape[1] != out_hw[1]):
        zy = out_hw[0] / float(d_raw.shape[0])
        zx = out_hw[1] / float(d_raw.shape[1])
        d_raw = zoom(d_raw, (zy, zx), order=3, mode="nearest")[: out_hw[0], : out_hw[1]]

    d_mm = d_raw * 1000.0
    valid = np.isfinite(d_mm)
    z_norm = 1.0 - np.clip(d_mm / max(float(vmax_mm), 1e-4), 0.0, 1.0)
    idx = np.clip(np.rint(z_norm * 255.0), 0, 255).astype(np.int32)
    rgb = _SPECTRAL_R_LUT[idx]
    rgb[~valid] = 0
    return rgb


def _encode_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _encode_png(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def _make_blueprint(*, has_cams: bool, has_overview: bool, left_tactile_active: bool, left_pad_name: str = "left_pad_in"):
    import rerun.blueprint as rrb

    rows = []
    shares = []
    if has_cams or has_overview:
        head_views = []
        if has_overview:
            head_views.append(rrb.Spatial2DView(origin="qa_spectator/overview_rgb", name="Studio 3/4 Overview (QA)"))
        if has_cams:
            head_views.extend(
                [
                    rrb.Spatial2DView(origin="cameras/head_d435i/rgb", name="Head D435i RGB (848x480)"),
                    rrb.Spatial2DView(origin="cameras/head_d435i/ir_left", name="Head D435i Active-IR Left"),
                    rrb.Spatial2DView(origin="cameras/head_d435i/ir_right", name="Head D435i Active-IR Right"),
                ]
            )
        rows.append(rrb.Horizontal(*head_views, name="Head D435i & Overview"))
        shares.append(1.15)

    if has_cams:
        rows.append(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="cameras/left_wrist_d405/rgb_left", name="Left Wrist D405 Left"),
                rrb.Spatial2DView(origin="cameras/left_wrist_d405/rgb_right", name="Left Wrist D405 Right"),
                rrb.Spatial2DView(origin="cameras/right_wrist_d405/rgb_left", name="Right Wrist D405 Left"),
                rrb.Spatial2DView(origin="cameras/right_wrist_d405/rgb_right", name="Right Wrist D405 Right"),
                name="Dual Wrist D405 (848x480 Passive Stereo)",
            )
        )
        shares.append(1.0)

    if left_tactile_active:
        # Bimanual tactile view: show the highest-signal Left pad (e.g. `left_pad_out` on F1 blind
        # hex boss, `left_pad_in` on C4/G1/F5) alongside the active Right GelSight Mini pad!
        l_tag = "Out" if left_pad_name.endswith("out") else "In"
        rows.append(
            rrb.Horizontal(
                rrb.Spatial2DView(origin=f"tactile/{left_pad_name}/rgb", name=f"Left GelSight {l_tag} RGB (3-LED)"),
                rrb.Spatial2DView(origin=f"tactile/{left_pad_name}/depth_spectral_r", name=f"Left GelSight {l_tag} Depth (Spectral_r)"),
                rrb.Spatial2DView(origin="tactile/right_pad_in/rgb", name="Right GelSight In RGB (3-LED)"),
                rrb.Spatial2DView(origin="tactile/right_pad_in/depth_spectral_r", name="Right GelSight In Depth (Spectral_r)"),
                name="Bimanual GelSight Mini 4.25mm Tactile (Left + Right Grippers)",
            )
        )
    else:
        rows.append(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="tactile/right_pad_in/rgb", name="GelSight Mini R-In RGB (3-LED + 7x9 Markers)"),
                rrb.Spatial2DView(origin="tactile/right_pad_in/depth_spectral_r", name="GelSight Mini R-In Depth (Spectral_r, near=blue)"),
                rrb.Spatial2DView(origin="tactile/right_pad_out/rgb", name="GelSight Mini R-Out RGB (3-LED + 7x9 Markers)"),
                rrb.Spatial2DView(origin="tactile/right_pad_out/depth_spectral_r", name="GelSight Mini R-Out Depth (Spectral_r, near=blue)"),
                name="GelSight Mini 4.25mm Tactile (Right Active Gripper)",
            )
        )
    shares.append(0.95)

    rows.append(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name="3D Bimanual Workspace & Trajectories"),
            rrb.TimeSeriesView(origin="plots/tactile_force_n", name="Bilateral Tactile Forces [N]"),
            rrb.TimeSeriesView(origin="plots/task_metrics", name="Task Evaluation Metrics"),
            rrb.TimeSeriesView(origin="plots/gripper_width_mm", name="Gripper Width [mm] & Slip"),
            name="3D Kinematics & Telemetry",
        )
    )
    shares.append(1.05)

    return rrb.Blueprint(rrb.Vertical(*rows, row_shares=shares), collapse_panels=True)


def export_hdf5_to_rrd(
    hdf5_path: str | Path,
    rrd_path: Optional[str | Path] = None,
    *,
    spawn: bool = False,
    jpeg_quality: int = 92,
) -> Optional[Path]:
    """Convert a RoboExact `.hdf5` episode into a cleanly flushed, reproducible Rerun `.rrd` file."""
    import rerun as rr

    h5p = Path(hdf5_path).resolve()
    if not h5p.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {h5p}")

    out_rrd = Path(rrd_path).resolve() if rrd_path is not None else h5p.with_suffix(".rrd")

    with h5py.File(str(h5p), "r") as f:
        if "timestamps/step_index" not in f or int(f["timestamps/step_index"].shape[0]) == 0:
            raise ValueError(f"HDF5 episode contains 0 recorded steps: {h5p}")

        task_id = str(f.attrs.get("task_id", "roboexact"))
        difficulty = str(f.attrs.get("difficulty", "L1"))
        seed = int(f.attrs.get("seed", 0))
        success = bool(f.attrs.get("success", False))
        cal_json = str(f.attrs.get("calibration_json", "{}"))
        metrics_json = str(f.attrs.get("final_metrics_json", "{}"))
        T = int(f["timestamps/step_index"].shape[0])

        cam_keys_all = (
            ("observations/cameras/head_d435i/rgb", "cameras/head_d435i/rgb", False),
            ("observations/cameras/head_d435i/ir_left", "cameras/head_d435i/ir_left", True),
            ("observations/cameras/head_d435i/ir_right", "cameras/head_d435i/ir_right", True),
            ("observations/cameras/left_wrist_d405/rgb_left", "cameras/left_wrist_d405/rgb_left", False),
            ("observations/cameras/left_wrist_d405/rgb_right", "cameras/left_wrist_d405/rgb_right", False),
            ("observations/cameras/right_wrist_d405/rgb_left", "cameras/right_wrist_d405/rgb_left", False),
            ("observations/cameras/right_wrist_d405/rgb_right", "cameras/right_wrist_d405/rgb_right", False),
        )
        present_cams = [item for item in cam_keys_all if item[0] in f]
        has_cams = len(present_cams) > 0
        has_overview = "qa_spectator/overview_rgb" in f

        f_oracle = f["observations/tactile/track3a_oracle_force_w_25hz"][:]
        left_tactile_active = bool(float(np.linalg.norm(f_oracle[:, 0:2, :], axis=-1).max()) > 0.25)
        dep_left = f["observations/tactile/track1_depth_fov_m"][:, 0:2, :, :]
        left_pad_name = "left_pad_out" if float(np.nanmax(dep_left[:, 1])) > float(np.nanmax(dep_left[:, 0])) * 1.15 else "left_pad_in"

        app_id = f"RoboExact_{task_id}_{difficulty}_seed{seed}"
        blueprint = _make_blueprint(
            has_cams=has_cams,
            has_overview=has_overview,
            left_tactile_active=left_tactile_active,
            left_pad_name=left_pad_name,
        )
        rec = rr.RecordingStream(app_id)
        if spawn:
            rec.spawn()
            rec.send_blueprint(blueprint)
        else:
            out_rrd.parent.mkdir(parents=True, exist_ok=True)
            rec.save(str(out_rrd), default_blueprint=blueprint)

        try:
            rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
            cam_desc = (
                f"Option B — {len(present_cams)} raw commercial streams (NO OpenCV SGBM)"
                if has_cams
                else "Physics + Tactile only (no camera streams in this HDF5)"
            )
            md_summary = (
                f"# RoboExact Episode Replay\n\n"
                f"- **Task**: `{task_id}` (`{difficulty}`, seed `{seed}`)\n"
                f"- **Success**: `{success}` | **Steps**: `{T}` (`{T/25.0:.2f} s @ 25 Hz`)\n"
                f"- **Camera Rig**: {cam_desc}\n"
                f"- **Tactile**: 4x GelSight Mini `4.25 mm` (`80 kPa` Shore 00-20, 3-LED + 7x9 markers)\n"
                f"- **Final Metrics**: `{metrics_json}`\n"
                f"- **Calibration**: `{cal_json[:600]}...`\n"
            )
            rec.log("episode_info", rr.TextDocument(md_summary, media_type=rr.MediaType.MARKDOWN), static=True)

            table_corners = np.array(
                [
                    [-0.20, -0.70, 0.75],
                    [0.90, -0.70, 0.75],
                    [0.90, 0.70, 0.75],
                    [-0.20, 0.70, 0.75],
                    [-0.20, -0.70, 0.75],
                ],
                dtype=np.float32,
            )
            rec.log(
                "world/optical_bench_outline",
                rr.LineStrips3D([table_corners], colors=[[160, 170, 185]], radii=[0.004]),
                static=True,
            )

            sim_times = f["timestamps/sim_time_s"][:]
            step_ids = f["timestamps/step_index"][:]
            ee_l = f["observations/proprio/ee_pose_left_w"][:]
            ee_r = f["observations/proprio/ee_pose_right_w"][:]
            grip_l = f["observations/proprio/gripper_width_left_m"][:]
            grip_r = f["observations/proprio/gripper_width_right_m"][:]
            f_est = f["observations/tactile/track2_est_force_w"][:]
            slip_oracle = f["observations/tactile/track3a_oracle_slip_25hz"][:]
            phases = [bytes(p).split(b"\x00", 1)[0].decode("utf-8", errors="ignore") for p in f["actions/phase"][:]]
            tracked_poses = f["eval/tracked_body_poses"][:] if "eval/tracked_body_poses" in f else None

            # Load ALL scalar numeric eval/* metrics dynamically for any task!
            eval_scalars: dict[str, np.ndarray] = {}
            if "eval" in f:
                for k, ds in f["eval"].items():
                    if k in ("tracked_body_poses", "success") or ds.ndim != 1:
                        continue
                    if np.issubdtype(ds.dtype, np.number):
                        eval_scalars[k] = ds[:]

            max_depth_mm = float(np.nanmax(f["observations/tactile/track1_depth_fov_m"][:]) * 1000.0)
            vmax_mm = max(0.65, min(2.0, max_depth_mm * 1.15))

            ee_l_trail = []
            ee_r_trail = []
            obj_trails: list[list[list[float]]] = (
                [[] for _ in range(tracked_poses.shape[1])] if tracked_poses is not None else []
            )
            obj_colors = [[40, 190, 255], [255, 190, 50], [110, 230, 130], [230, 110, 220]]
            pad_names = ("left_pad_in", "left_pad_out", "right_pad_in", "right_pad_out")

            for t in range(T):
                rec.set_time("step", sequence=int(step_ids[t]))
                rec.set_time("sim_time", duration=float(sim_times[t]))

                if has_overview:
                    ov = f["qa_spectator/overview_rgb"][t]
                    rec.log("qa_spectator/overview_rgb", rr.EncodedImage(contents=_encode_jpeg(ov, jpeg_quality), media_type="image/jpeg"))

                for h5_key, rr_path, is_ir in present_cams:
                    img = f[h5_key][t]
                    if is_ir:
                        rec.log(rr_path, rr.EncodedImage(contents=_encode_png(img), media_type="image/png"))
                    else:
                        rec.log(rr_path, rr.EncodedImage(contents=_encode_jpeg(img, jpeg_quality), media_type="image/jpeg"))

                tac_rgb = f["observations/tactile/track1_rgb_fov"][t]
                tac_dep = f["observations/tactile/track1_depth_fov_m"][t]
                tac_flw = f["observations/tactile/track1_marker_flow_m"][t]
                H_opt, W_opt = tac_rgb.shape[1], tac_rgb.shape[2]
                H_f, W_f = tac_dep.shape[1], tac_dep.shape[2]
                for p_idx, pname in enumerate(pad_names):
                    rec.log(f"tactile/{pname}/rgb", rr.EncodedImage(contents=_encode_png(tac_rgb[p_idx]), media_type="image/png"))
                    dep_hi = colorize_tactile_depth_spectral_r(tac_dep[p_idx], vmax_mm=vmax_mm, out_hw=(H_opt, W_opt))
                    rec.log(f"tactile/{pname}/depth_spectral_r", rr.EncodedImage(contents=_encode_png(dep_hi), media_type="image/png"))

                    flw_mag = np.hypot(tac_flw[p_idx, ..., 0], tac_flw[p_idx, ..., 1])
                    origins, vecs = [], []
                    if float(flw_mag.max()) > 1.5e-5:
                        ys = np.linspace(H_opt * 0.12, H_opt * 0.88, 6)
                        xs = np.linspace(W_opt * 0.12, W_opt * 0.88, 8)
                        scale_px_per_m = (W_opt / 0.0186) * 2.5
                        for yv in ys:
                            iy = int(np.clip(round(yv / H_opt * (H_f - 1)), 0, H_f - 1))
                            for xv in xs:
                                ix = int(np.clip(round(xv / W_opt * (W_f - 1)), 0, W_f - 1))
                                vx = float(tac_flw[p_idx, iy, ix, 0]) * scale_px_per_m
                                vy = float(tac_flw[p_idx, iy, ix, 1]) * scale_px_per_m
                                if math.hypot(vx, vy) > 0.3:
                                    origins.append([xv, yv])
                                    vecs.append([vx, vy])
                    if origins:
                        rec.log(
                            f"tactile/{pname}/rgb/shear_flow",
                            rr.Arrows2D(origins=origins, vectors=vecs, colors=[[255, 220, 40]], radii=[1.0]),
                        )
                    else:
                        rec.log(f"tactile/{pname}/rgb/shear_flow", rr.Clear(recursive=False))

                ee_l_trail.append(ee_l[t, :3].tolist())
                ee_r_trail.append(ee_r[t, :3].tolist())
                rec.log("world/ee_left_tcp", rr.Points3D([ee_l[t, :3]], colors=[[70, 150, 255]], radii=[0.014], labels=["L_TCP"]))
                rec.log("world/ee_left_trail", rr.LineStrips3D([ee_l_trail], colors=[[70, 150, 255]], radii=[0.003]))
                rec.log("world/ee_right_tcp", rr.Points3D([ee_r[t, :3]], colors=[[255, 130, 50]], radii=[0.014], labels=[f"R_TCP ({phases[t]})"]))
                rec.log("world/ee_right_trail", rr.LineStrips3D([ee_r_trail], colors=[[255, 150, 60]], radii=[0.003]))
                if tracked_poses is not None:
                    for obj_i in range(tracked_poses.shape[1]):
                        mp = tracked_poses[t, obj_i, :3]
                        obj_trails[obj_i].append(mp.tolist())
                        col = obj_colors[obj_i % len(obj_colors)]
                        rec.log(f"world/object_{obj_i}", rr.Points3D([mp], colors=[col], radii=[0.020], labels=[f"Obj_{obj_i}"]))
                        rec.log(f"world/object_{obj_i}_trail", rr.LineStrips3D([obj_trails[obj_i]], colors=[col], radii=[0.0025]))

                f_lin = float(np.linalg.norm(f_oracle[t, 0]))
                f_lout = float(np.linalg.norm(f_oracle[t, 1]))
                f_rin = float(np.linalg.norm(f_oracle[t, 2]))
                f_rout = float(np.linalg.norm(f_oracle[t, 3]))
                rec.log("plots/tactile_force_n/left_pad_sum", rr.Scalars(f_lin + f_lout))
                rec.log("plots/tactile_force_n/right_pad_in", rr.Scalars(f_rin))
                rec.log("plots/tactile_force_n/right_pad_out", rr.Scalars(f_rout))
                rec.log("plots/tactile_force_n/right_track2_est_sum", rr.Scalars(float(np.linalg.norm(f_est[t, 2]) + np.linalg.norm(f_est[t, 3]))))

                for mkey, arr in eval_scalars.items():
                    val = float(arr[t])
                    if math.isfinite(val):
                        rec.log(f"plots/task_metrics/{mkey}", rr.Scalars(val))

                rec.log("plots/gripper_width_mm/right_gap_mm", rr.Scalars(float(grip_r[t] * 1000.0)))
                rec.log("plots/gripper_width_mm/left_gap_mm", rr.Scalars(float(grip_l[t] * 1000.0)))
                rec.log("plots/gripper_width_mm/max_slip_ratio_x100", rr.Scalars(float(np.max(slip_oracle[t]) * 100.0)))
        finally:
            if not spawn:
                rec.flush()
                rec.disconnect()

    if not spawn:
        print(f"[Rerun Replay] Recorded reproducible .rrd -> {out_rrd} ({out_rrd.stat().st_size / (1024*1024):.2f} MB, {T} ticks)")
        return out_rrd
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay RoboExact HDF5 episode into reproducible Rerun .rrd")
    ap.add_argument("hdf5_path", help="Input RoboExact .hdf5 episode path")
    ap.add_argument("--save-rrd", default=None, help="Output .rrd path (default: <hdf5_stem>.rrd)")
    ap.add_argument("--spawn", action="store_true", help="Open directly in live Rerun Viewer instead of saving .rrd")
    ap.add_argument("--jpeg-quality", type=int, default=92)
    args = ap.parse_args()

    export_hdf5_to_rrd(args.hdf5_path, args.save_rrd, spawn=args.spawn, jpeg_quality=args.jpeg_quality)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
