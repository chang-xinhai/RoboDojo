#!/usr/bin/env python3
"""Run RoboExact G7 Canary Batch Rollouts with Real Isaac Sim 6.2 RTX + cuRoboV2-Fast + HDF5 + Rerun `.rrd`.

Generates verified successful trajectories across randomized L1 / L2 / L3 scenes:
  - Physics: 1 kHz CUDA-Graph NVIDIA Newton 1.6.1 `SolverMuJoCo` + `FlashTac` 4.25 mm GelSight Mini
  - Visuals: Real NVIDIA Isaac Sim 6.2 RTX hosting the official Franka FR3 Duo USD + Franka Hand +
             Panda-Adapter-GS-Mini + GelSight Mini + 2x D405 + Head D435i (Option B: strictly 7 raw
             authentic commercial camera streams, NO derived OpenCV SGBM depth!)
  - Storage: Strictly causal `(obs_t, action_t)` lossless LeRobot-style `.hdf5` episodes +
             reproducible Rerun `.rrd` replays + multi-phase PNG keyframe sheets.

IMPORTANT: Keep `CUDA_VISIBLE_DEVICES` unset when using `--render-backend isaac_rtx` so Isaac Sim 6.2
matches Vulkan and CUDA GPUs cleanly; select a healthy GPU via `--device` or `ROBOEXACT_DEVICE`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image


def _save_phase_keyframe_mosaic(
    out_png: Path,
    obs,
    overview_rgb: Optional[np.ndarray],
    title: str,
) -> None:
    """Save a crisp 3x4 high-res diagnostic contact sheet of ALL 7 raw cameras + overview + 4 GelSight pads."""
    from PIL import ImageDraw
    from scripts.replay_hdf5_rerun import colorize_tactile_depth_spectral_r

    tw, th = 424, 240
    header_h = 38
    canvas = Image.new("RGB", (tw * 4, th * 3 + header_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 11), title, fill=(235, 240, 248))

    def _paste(col: int, row: int, arr: Optional[np.ndarray], label: str) -> None:
        x0, y0 = col * tw, header_h + row * th
        if arr is not None:
            im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
            if im.mode != "RGB":
                im = im.convert("RGB")
            im = im.resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + tw, y0 + 22], fill=(12, 14, 18))
        draw.text((x0 + 8, y0 + 5), label, fill=(225, 232, 242))

    cams = obs.cameras
    if cams is not None:
        _paste(0, 0, overview_rgb, "QA Studio Overview (Official FR3 Duo)")
        _paste(1, 0, cams.head_rgb, "Head D435i RGB (848x480)")
        _paste(2, 0, cams.head_ir_left, "Head D435i Active-IR Left (850nm)")
        _paste(3, 0, cams.head_ir_right, "Head D435i Active-IR Right (850nm)")

        _paste(0, 1, cams.left_wrist_rgb_left, "Left Wrist D405 RGB-L (848x480)")
        _paste(1, 1, cams.left_wrist_rgb_right, "Left Wrist D405 RGB-R (848x480)")
        _paste(2, 1, cams.right_wrist_rgb_left, "Right Wrist D405 RGB-L (848x480)")
        _paste(3, 1, cams.right_wrist_rgb_right, "Right Wrist D405 RGB-R (848x480)")

    tac = obs.tactile
    f_rin = float(np.linalg.norm(tac.oracle_force_w_25hz[2]))
    f_rout = float(np.linalg.norm(tac.oracle_force_w_25hz[3]))
    d_rin_mm = float(tac.tactile_depth_fov[2].max() * 1e3)
    d_rout_mm = float(tac.tactile_depth_fov[3].max() * 1e3)
    vmax_mm = max(0.65, max(d_rin_mm, d_rout_mm) * 1.15)
    _paste(0, 2, tac.tactile_rgb_fov[2], f"GelSight Mini R-In RGB ({f_rin:.2f} N)")
    _paste(1, 2, colorize_tactile_depth_spectral_r(tac.tactile_depth_fov[2], vmax_mm, out_hw=(180, 240)), f"GelSight Mini R-In Depth (max {d_rin_mm:.2f} mm, near=blue)")
    _paste(2, 2, tac.tactile_rgb_fov[3], f"GelSight Mini R-Out RGB ({f_rout:.2f} N)")
    _paste(3, 2, colorize_tactile_depth_spectral_r(tac.tactile_depth_fov[3], vmax_mm, out_hw=(180, 240)), f"GelSight Mini R-Out Depth (max {d_rout_mm:.2f} mm, near=blue)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_single_episode(
    difficulty: str,
    seed: int,
    planner,
    use_curobo: bool,
    max_steps: int,
    render_cameras: bool,
    render_backend: str,
    save_hdf5_dir: Optional[Path],
    export_rrd: bool,
    keyframes_dir: Optional[Path],
    stencil_path: str,
    device: str,
):
    from roboexact.core.contracts import ActionPacket, EpisodeResult
    from roboexact.env.base_env import RoboExactEnv, RoboExactEnvConfig
    from roboexact.env.physics_verifier import audit_visible_state_proxy_isolation
    from roboexact.env.task_registry import make_task
    from roboexact.io.hdf5_recorder import HDF5EpisodeRecorder
    from roboexact.tasks.g7_maxwell_mount import G7MaxwellExpertController

    task = make_task("g7_maxwell_mount", difficulty=difficulty)
    env_cfg = RoboExactEnvConfig(
        stencil_path=stencil_path,
        render_cameras=render_cameras,
        render_backend=render_backend,
        include_overview_cam=True,
        compute_sgm_depth=False,  # Option B: strictly 7 raw commercial camera inputs!
        device=device,
    )
    env = RoboExactEnv(task=task, cfg=env_cfg)
    expert = G7MaxwellExpertController(planner=planner, use_curobo=use_curobo)

    t0 = time.perf_counter()
    obs, proxy = env.reset(seed=seed)
    iso_ok, iso_violations = audit_visible_state_proxy_isolation(proxy)
    if not iso_ok:
        raise RuntimeError(f"VisibleStateProxy isolation violated: {iso_violations}")
    expert.reset()

    hdf5_rec = None
    hdf5_path = None
    if save_hdf5_dir is not None:
        hdf5_path = save_hdf5_dir / f"g7_{difficulty}_seed{seed}.hdf5"
        cal = {
            "rig_spec": env.rig_spec.summary_dict(),
            "visible_staging_proxy": {
                "task_id": proxy.task_id,
                "difficulty": proxy.difficulty,
                "visible_objects": dict(proxy.visible_objects),
            },
        }
        hdf5_rec = HDF5EpisodeRecorder(
            out_path=hdf5_path,
            task_id="g7_maxwell_mount",
            difficulty=difficulty,
            seed=seed,
            calibration=cal,
            render_backend=render_backend if render_cameras else "none",
        )

    force_hist: List[float] = []
    captured_phases: set[str] = set()
    cur_status = env.evaluate_current(obs)
    last_action: Optional[ActionPacket] = None
    n_steps = 0

    try:
        for step_idx in range(1, max_steps + 1):
            proxy = env.get_visible_state_proxy()
            # Strictly causal (obs_t, action_t) snapshot BEFORE env.step(action_t)
            obs_pre = obs
            overview_pre = env.last_overview_rgb
            poses_pre = env.get_tracked_body_poses()
            status_pre = cur_status

            action = expert.step(obs_pre, proxy)
            last_action = action

            if hdf5_rec is not None:
                hdf5_rec.append_step(
                    obs=obs_pre,
                    action=action,
                    status=status_pre,
                    tracked_body_poses=poses_pre,
                    overview_rgb=overview_pre,
                )

            if keyframes_dir is not None and render_cameras and step_idx == 1 and "START" not in captured_phases:
                captured_phases.add("START")
                phase0 = str(action.metadata.get("phase", getattr(expert, "phase", "APPROACH_PICK")))
                title0 = (
                    f"RoboExact G7 ({difficulty}, seed={seed}) | Step 0 | Phase={phase0} | "
                    f"pos={status_pre.metrics.get('pos_err_mm', 0):.3f}mm | rot={status_pre.metrics.get('rot_err_deg', 0):.3f}deg | "
                    f"preload={status_pre.metrics.get('peak_preload_n', 0):.2f}N | SUCCESS={status_pre.success}"
                )
                _save_phase_keyframe_mosaic(
                    keyframes_dir / f"g7_{difficulty}_seed{seed}_01_start.png",
                    obs_pre,
                    overview_pre,
                    title0,
                )

            obs, cur_status = env.step(action)
            n_steps = step_idx

            f_r = float(
                np.linalg.norm(obs.tactile.oracle_force_w_25hz[2])
                + np.linalg.norm(obs.tactile.oracle_force_w_25hz[3])
            )
            force_hist.append(f_r)

            if keyframes_dir is not None and render_cameras:
                phase = str(action.metadata.get("phase", getattr(expert, "phase", "")))
                want_snap = (
                    (phase == "LIFT" and f_r > 10.0 and "GRASP_LIFT" not in captured_phases)
                    or (phase == "PRELOAD" and cur_status.metrics.get("peak_preload_n", 0.0) >= 1.5 and "PRELOAD" not in captured_phases)
                    or (cur_status.done and "SEATED" not in captured_phases)
                )
                if want_snap:
                    tag = (
                        "02_grasp_lift"
                        if phase == "LIFT"
                        else "03_preload_contact"
                        if phase == "PRELOAD"
                        else "04_seated_success"
                    )
                    captured_phases.add("GRASP_LIFT" if phase == "LIFT" else "PRELOAD" if phase == "PRELOAD" else "SEATED")
                    title = (
                        f"RoboExact G7 ({difficulty}, seed={seed}) | Step {step_idx} | Phase={phase} | "
                        f"pos={cur_status.metrics.get('pos_err_mm', 0):.3f}mm | rot={cur_status.metrics.get('rot_err_deg', 0):.3f}deg | "
                        f"preload={cur_status.metrics.get('peak_preload_n', 0):.2f}N | SUCCESS={cur_status.success}"
                    )
                    _save_phase_keyframe_mosaic(
                        keyframes_dir / f"g7_{difficulty}_seed{seed}_{tag}.png",
                        obs,
                        env.last_overview_rgb,
                        title,
                    )

            if cur_status.done:
                break

        # Append final terminal settled observation (obs_T) paired with stationary hold command
        if hdf5_rec is not None and last_action is not None:
            hold_act = ActionPacket(
                q_target_left=last_action.q_target_left.copy(),
                q_target_right=last_action.q_target_right.copy(),
                gripper_width_left_m=float(last_action.gripper_width_left_m),
                gripper_width_right_m=float(last_action.gripper_width_right_m),
                metadata={"phase": "TERMINAL_HOLD"},
            )
            hdf5_rec.append_step(
                obs=obs,
                action=hold_act,
                status=cur_status,
                tracked_body_poses=env.get_tracked_body_poses(),
                overview_rgb=env.last_overview_rgb,
            )

        wall_s = time.perf_counter() - t0
        metrics = dict(cur_status.metrics)
        metrics["wall_time_s"] = round(wall_s, 3)
        metrics["max_tactile_force_n"] = round(max(force_hist) if force_hist else 0.0, 3)
        metrics["rendered_cameras"] = bool(render_cameras)

        artifacts: Dict[str, str] = {}
        if hdf5_rec is not None and hdf5_path is not None:
            hdf5_rec.finalize(success=bool(cur_status.success), final_metrics=metrics)
            artifacts["episode_hdf5"] = str(hdf5_path)
            if export_rrd and render_cameras:
                from scripts.replay_hdf5_rerun import export_hdf5_to_rrd

                rrd_path = export_hdf5_to_rrd(hdf5_path, hdf5_path.with_suffix(".rrd"), spawn=False)
                if rrd_path is not None:
                    artifacts["rerun_rrd"] = str(rrd_path)
    finally:
        if hdf5_rec is not None:
            hdf5_rec.close()

    return EpisodeResult(
        task_id="g7_maxwell_mount",
        difficulty=difficulty,
        seed=seed,
        success=bool(cur_status.success),
        steps=n_steps,
        sim_time_s=round(obs.sim_time_s, 3),
        wall_time_s=round(wall_s, 3),
        metrics=metrics,
        failure_reason=cur_status.failure_reason,
        artifacts=artifacts,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run RoboExact G7 Canary Batch with Isaac Sim 6.2 RTX + HDF5 + Rerun .rrd")
    ap.add_argument("--difficulties", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--episodes-per-level", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--no-curobo", action="store_true", help="Disable cuRoboV2-Fast (fallback IK only).")
    ap.add_argument("--render-backend", default="isaac_rtx", choices=["isaac_rtx", "warp_raycast", "none"])
    ap.add_argument("--render-all", action="store_true", help="Render 7-cam RTX on every episode (default: first per level).")
    ap.add_argument("--no-rrd", action="store_true", help="Skip automatic HDF5 -> Rerun .rrd conversion.")
    ap.add_argument("--device", default=None, help="CUDA device (default: ROBOEXACT_DEVICE or healthy CUDA probe).")
    ap.add_argument("--stencil", default="assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz")
    ap.add_argument("--min-success-rate", type=float, default=1.0)
    ap.add_argument("--out-dir", default="outputs/g7_canary")
    args = ap.parse_args()

    # CRITICAL: Boot Isaac Sim 6.2 AppLauncher BEFORE importing `newton`, `pxr`, or `curobo`!
    device = args.device or os.environ.get("ROBOEXACT_DEVICE") or "cuda:0"
    if args.render_backend == "isaac_rtx":
        from roboexact.camera.isaac_rtx_renderer import ensure_isaac_sim_app

        ensure_isaac_sim_app(device=device)

    from roboexact.core.gpu_guard import select_healthy_cuda_device
    from roboexact.core.seeding import derive_seed
    from roboexact.planner.curobo_v2_planner import CuRoboV2ArmPlanner

    if args.device is None and not os.environ.get("ROBOEXACT_DEVICE") and args.render_backend != "isaac_rtx":
        device = select_healthy_cuda_device()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kf_dir = out_dir / "keyframes"

    planner = None
    if not args.no_curobo:
        t_p0 = time.perf_counter()
        planner = CuRoboV2ArmPlanner(side="right", device=device)
        print(f"[G7 Canary] cuRoboV2-Fast initialized on {device} in {time.perf_counter() - t_p0:.2f}s", flush=True)

    results = []
    for diff in args.difficulties:
        for idx in range(args.episodes_per_level):
            seed = derive_seed(f"g7:{diff}:{args.base_seed}:{idx}")
            do_render = (args.render_backend != "none") and (args.render_all or idx == 0)
            res = run_single_episode(
                difficulty=diff,
                seed=seed,
                planner=planner,
                use_curobo=not args.no_curobo,
                max_steps=args.max_steps,
                render_cameras=do_render,
                render_backend=args.render_backend,
                save_hdf5_dir=out_dir,
                export_rrd=not args.no_rrd,
                keyframes_dir=kf_dir if do_render else None,
                stencil_path=args.stencil,
                device=device,
            )
            results.append(res)
            print(
                f"  [{diff} #{idx+1}/{args.episodes_per_level} seed={seed}] "
                f"success={res.success} | steps={res.steps} | wall={res.wall_time_s:.2f}s | "
                f"rendered={res.metrics.get('rendered_cameras')} | "
                f"pos={res.metrics.get('pos_err_mm', -1):.3f}mm | rot={res.metrics.get('rot_err_deg', -1):.3f}deg | "
                f"pin={res.metrics.get('max_pin_err_mm', -1):.3f}mm | preload={res.metrics.get('peak_preload_n', -1):.2f}N | "
                f"hdf5={'YES' if res.artifacts.get('episode_hdf5') else 'NO'} | rrd={'YES' if res.artifacts.get('rerun_rrd') else 'NO'}",
                flush=True,
            )

    n_total = len(results)
    n_ok = sum(1 for r in results if r.success)
    rendered_times = [r.wall_time_s for r in results if bool(r.metrics.get("rendered_cameras", False))]
    physics_times = [r.wall_time_s for r in results if not bool(r.metrics.get("rendered_cameras", False))]
    t_roll_rendered: Optional[float] = float(np.mean(rendered_times)) if rendered_times else None
    t_roll_physics: Optional[float] = float(np.mean(physics_times)) if physics_times else None
    if args.render_backend == "isaac_rtx" and t_roll_rendered is not None:
        capacity_ok: Optional[bool] = bool(t_roll_rendered <= 132.9)
    else:
        capacity_ok = None

    summary: Dict[str, Any] = {
        "task_id": "g7_maxwell_mount",
        "device": device,
        "render_backend": args.render_backend,
        "camera_option": "Option_B_7raw_D435i_2xD405_no_SGBM",
        "use_curobo_v2_fast": not args.no_curobo,
        "total_episodes": n_total,
        "success_count": n_ok,
        "success_rate": round(n_ok / max(n_total, 1), 4),
        "by_difficulty": {
            d: {
                "total": sum(1 for r in results if r.difficulty == d),
                "success": sum(1 for r in results if r.difficulty == d and r.success),
            }
            for d in args.difficulties
        },
        "mean_t_roll_rendered_s": round(t_roll_rendered, 3) if t_roll_rendered is not None else None,
        "mean_t_roll_physics_s": round(t_roll_physics, 3) if t_roll_physics is not None else None,
        "l40_capacity_limit_s": 132.9,
        "l40_capacity_gate_passed": capacity_ok,
        "episodes": [asdict(r) for r in results],
    }
    report_path = out_dir / "g7_batch_results.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rendered_str = f"{t_roll_rendered:.2f}s" if t_roll_rendered is not None else "N/A"
    physics_str = f"{t_roll_physics:.2f}s" if t_roll_physics is not None else "N/A"
    print(
        f"\n[G7 Canary] Summary: {n_ok}/{n_total} succeeded ({summary['success_rate']*100:.1f}%) | "
        f"backend={args.render_backend} | t_roll_rendered={rendered_str} | t_roll_physics={physics_str} | "
        f"capacity_gate={capacity_ok} | Report: {report_path}",
        flush=True,
    )
    if planner is not None:
        planner.close()
    rate = n_ok / max(n_total, 1)
    cap_pass = True if capacity_ok is None else capacity_ok
    return 0 if (n_total > 0 and rate >= float(args.min_success_rate) and cap_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
