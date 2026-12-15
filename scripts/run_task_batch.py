#!/usr/bin/env python3
"""Unified Multi-Task RoboExact Batch Runner (Real Isaac Sim 6.2 RTX + Bimanual cuRoboV2-Fast + HDF5 + Rerun).

Runs ANY registered RoboExact task (`g7_maxwell_mount`, `f1_fairing_hex_fastener`, `g1_planetary_gearbox`,
`f5_blind_dovetail_wedge`, `c4_overcenter_latch_vial`) across L1/L2/L3, recording strictly causal
`(obs_t, action_t)` + terminal `obs_T` lossless `.hdf5` episodes, bimanual keyframe sheets, and
optional `.rrd` Rerun recordings.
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


def save_bimanual_keyframe_mosaic(
    out_png: Path,
    obs,
    overview_rgb: Optional[np.ndarray],
    title: str,
) -> None:
    """Save a 4x4 diagnostic sheet: Overview+Head | Dual Wrists | Left GelSight | Right GelSight."""
    from PIL import ImageDraw
    from scripts.replay_hdf5_rerun import colorize_tactile_depth_spectral_r

    tw, th = 424, 240
    header_h = 38
    tac = obs.tactile
    f_l = float(np.linalg.norm(tac.oracle_force_w_25hz[0]) + np.linalg.norm(tac.oracle_force_w_25hz[1]))
    f_r = float(np.linalg.norm(tac.oracle_force_w_25hz[2]) + np.linalg.norm(tac.oracle_force_w_25hz[3]))
    show_both = f_l > 0.15

    n_rows = 4 if show_both else 3
    canvas = Image.new("RGB", (tw * 4, th * n_rows + header_h), (18, 20, 24))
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

    vmax_mm = max(0.65, float(tac.tactile_depth_fov.max() * 1e3) * 1.15)
    row_r = 2
    if show_both:
        f_lin = float(np.linalg.norm(tac.oracle_force_w_25hz[0]))
        f_lout = float(np.linalg.norm(tac.oracle_force_w_25hz[1]))
        d_lin = float(tac.tactile_depth_fov[0].max() * 1e3)
        d_lout = float(tac.tactile_depth_fov[1].max() * 1e3)
        _paste(0, 2, tac.tactile_rgb_fov[0], f"Left GelSight In RGB ({f_lin:.2f} N)")
        _paste(1, 2, colorize_tactile_depth_spectral_r(tac.tactile_depth_fov[0], vmax_mm, (180, 240)), f"Left GelSight In Depth ({d_lin:.2f} mm, near=blue)")
        _paste(2, 2, tac.tactile_rgb_fov[1], f"Left GelSight Out RGB ({f_lout:.2f} N)")
        _paste(3, 2, colorize_tactile_depth_spectral_r(tac.tactile_depth_fov[1], vmax_mm, (180, 240)), f"Left GelSight Out Depth ({d_lout:.2f} mm, near=blue)")
        row_r = 3

    f_rin = float(np.linalg.norm(tac.oracle_force_w_25hz[2]))
    f_rout = float(np.linalg.norm(tac.oracle_force_w_25hz[3]))
    d_rin = float(tac.tactile_depth_fov[2].max() * 1e3)
    d_rout = float(tac.tactile_depth_fov[3].max() * 1e3)
    _paste(0, row_r, tac.tactile_rgb_fov[2], f"Right GelSight In RGB ({f_rin:.2f} N)")
    _paste(1, row_r, colorize_tactile_depth_spectral_r(tac.tactile_depth_fov[2], vmax_mm, (180, 240)), f"Right GelSight In Depth ({d_rin:.2f} mm, near=blue)")
    _paste(2, row_r, tac.tactile_rgb_fov[3], f"Right GelSight Out RGB ({f_rout:.2f} N)")
    _paste(3, row_r, colorize_tactile_depth_spectral_r(tac.tactile_depth_fov[3], vmax_mm, (180, 240)), f"Right GelSight Out Depth ({d_rout:.2f} mm, near=blue)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_task_episode(
    task_id: str,
    difficulty: str,
    seed: int,
    planners: Dict[str, Any],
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

    task = make_task(task_id, difficulty=difficulty)
    env_cfg = RoboExactEnvConfig(
        stencil_path=stencil_path,
        render_cameras=render_cameras,
        render_backend=render_backend,
        include_overview_cam=True,
        compute_sgm_depth=False,
        device=device,
    )
    env = RoboExactEnv(task=task, cfg=env_cfg)
    expert = task.make_expert(planners=planners, use_curobo=use_curobo)

    t0 = time.perf_counter()
    obs, proxy = env.reset(seed=seed)
    iso_ok, iso_violations = audit_visible_state_proxy_isolation(proxy)
    if not iso_ok:
        raise RuntimeError(f"VisibleStateProxy isolation violated for {task_id}: {iso_violations}")
    expert.reset()

    hdf5_rec = None
    hdf5_path = None
    if save_hdf5_dir is not None:
        hdf5_path = save_hdf5_dir / f"{task_id}_{difficulty}_seed{seed}.hdf5"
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
            task_id=task_id,
            difficulty=difficulty,
            seed=seed,
            calibration=cal,
            render_backend=render_backend if render_cameras else "none",
        )

    cur_status = env.evaluate_current(obs)
    last_action: Optional[ActionPacket] = None
    max_tac_force = 0.0
    n_steps = 0
    seen_phases: set[str] = set()
    snap_idx = 0

    try:
        for step_idx in range(1, max_steps + 1):
            proxy = env.get_visible_state_proxy()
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

            phase = str(action.metadata.get("phase", getattr(expert, "phase", f"step_{step_idx}")))
            if keyframes_dir is not None and render_cameras and step_idx == 1:
                snap_idx += 1
                save_bimanual_keyframe_mosaic(
                    keyframes_dir / f"{task_id}_{difficulty}_seed{seed}_{snap_idx:02d}_start.png",
                    obs_pre,
                    overview_pre,
                    f"{task_id} ({difficulty}, seed={seed}) | Step 0 | Phase={phase} | SUCCESS={status_pre.success}",
                )
                seen_phases.add(phase)

            obs, cur_status = env.step(action)
            n_steps = step_idx
            f_all = float(np.linalg.norm(obs.tactile.oracle_force_w_25hz, axis=-1).sum())
            max_tac_force = max(max_tac_force, f_all)

            if keyframes_dir is not None and render_cameras:
                want_snap = (
                    (phase not in seen_phases and f_all > 1.0 and snap_idx < 5)
                    or cur_status.done
                )
                if want_snap:
                    snap_idx += 1
                    seen_phases.add(phase)
                    tag = ("final_success" if cur_status.success else "final_fail") if cur_status.done else phase.lower()[:22]
                    m_str = " | ".join(
                        f"{k}={v:.3f}" for k, v in list(cur_status.metrics.items())[:4] if isinstance(v, (int, float))
                    )
                    save_bimanual_keyframe_mosaic(
                        keyframes_dir / f"{task_id}_{difficulty}_seed{seed}_{snap_idx:02d}_{tag}.png",
                        obs,
                        env.last_overview_rgb,
                        f"{task_id} ({difficulty}, seed={seed}) | Step {step_idx} | Phase={phase} | {m_str} | SUCCESS={cur_status.success}",
                    )

            if cur_status.done:
                break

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
        metrics["max_tactile_force_n"] = round(max_tac_force, 3)
        metrics["rendered_cameras"] = bool(render_cameras)

        artifacts: Dict[str, str] = {}
        if hdf5_rec is not None and hdf5_path is not None:
            hdf5_rec.finalize(success=bool(cur_status.success), final_metrics=metrics)
            artifacts["episode_hdf5"] = str(hdf5_path)
            if export_rrd and render_cameras:
                try:
                    from scripts.replay_hdf5_rerun import export_hdf5_to_rrd

                    rrd_path = export_hdf5_to_rrd(hdf5_path, hdf5_path.with_suffix(".rrd"), spawn=False)
                    if rrd_path is not None:
                        artifacts["rerun_rrd"] = str(rrd_path)
                except ModuleNotFoundError as exc:
                    print(
                        f"[{task_id}] Skipping inline .rrd export ({exc}); run scripts/replay_hdf5_rerun.py where rerun-sdk is installed.",
                        flush=True,
                    )
    finally:
        if hdf5_rec is not None:
            hdf5_rec.close()

    return EpisodeResult(
        task_id=task_id,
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
    ap = argparse.ArgumentParser(description="Run any RoboExact benchmark task with real Isaac Sim 6.2 RTX + HDF5 + Rerun.")
    ap.add_argument("--task", required=True, help="Registered task_id (e.g. f1_fairing_hex_fastener, g1_planetary_gearbox, f5_blind_dovetail_wedge, c4_overcenter_latch_vial).")
    ap.add_argument("--difficulties", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--episodes-per-level", type=int, default=3)
    ap.add_argument("--base-seed", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-curobo", action="store_true")
    ap.add_argument("--render-backend", default="isaac_rtx", choices=["isaac_rtx", "warp_raycast", "none"])
    ap.add_argument("--render-all", action="store_true")
    ap.add_argument("--no-rrd", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--stencil", default="assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz")
    ap.add_argument("--min-success-rate", type=float, default=1.0)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.max_steps is None:
        args.max_steps = {
            "f5_blind_dovetail_wedge": 540,
            "f1_fairing_hex_fastener": 400,
        }.get(args.task, 360)

    device = args.device or os.environ.get("ROBOEXACT_DEVICE") or "cuda:0"
    if args.render_backend == "isaac_rtx":
        from roboexact.camera.isaac_rtx_renderer import ensure_isaac_sim_app

        ensure_isaac_sim_app(device=device)

    from roboexact.core.gpu_guard import select_healthy_cuda_device
    from roboexact.core.seeding import derive_seed
    from roboexact.planner.curobo_v2_planner import CuRoboV2ArmPlanner

    if args.device is None and not os.environ.get("ROBOEXACT_DEVICE") and args.render_backend != "isaac_rtx":
        device = select_healthy_cuda_device()

    out_dir = Path(args.out_dir or f"outputs/{args.task}")
    out_dir.mkdir(parents=True, exist_ok=True)
    kf_dir = out_dir / "keyframes"

    planners: Dict[str, Any] = {}
    if not args.no_curobo:
        t_p0 = time.perf_counter()
        # cuRobo v0.9.0 cuda.core backend requires cuda:0 when CUDA_VISIBLE_DEVICES is unset (Isaac Sim RTX multi-GPU).
        planner_dev = "cuda:0" if (args.render_backend == "isaac_rtx" and str(device).startswith("cuda")) else device
        planners["left"] = CuRoboV2ArmPlanner(side="left", device=planner_dev)
        planners["right"] = CuRoboV2ArmPlanner(side="right", device=planner_dev)
        print(f"[{args.task}] Bimanual cuRoboV2-Fast (left + right) ready on {planner_dev} in {time.perf_counter() - t_p0:.2f}s", flush=True)

    results = []
    for diff in args.difficulties:
        for idx in range(args.episodes_per_level):
            seed = derive_seed(f"{args.task}:{diff}:{args.base_seed}:{idx}")
            do_render = (args.render_backend != "none") and (args.render_all or idx == 0)
            res = run_task_episode(
                task_id=args.task,
                difficulty=diff,
                seed=seed,
                planners=planners,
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
                f"  [{args.task} {diff} #{idx+1}/{args.episodes_per_level} seed={seed}] "
                f"success={res.success} | steps={res.steps} | wall={res.wall_time_s:.2f}s | rendered={do_render} | "
                f"metrics={ {k: round(v, 3) if isinstance(v, float) else v for k, v in res.metrics.items() if k not in ('wall_time_s', 'rendered_cameras')} }",
                flush=True,
            )

    n_total = len(results)
    n_ok = sum(1 for r in results if r.success)
    rendered_times = [r.wall_time_s for r in results if bool(r.metrics.get("rendered_cameras", False))]
    physics_times = [r.wall_time_s for r in results if not bool(r.metrics.get("rendered_cameras", False))]
    t_roll_rendered = float(np.mean(rendered_times)) if rendered_times else None
    t_roll_physics = float(np.mean(physics_times)) if physics_times else None
    capacity_ok = bool(t_roll_rendered <= 132.9) if (args.render_backend == "isaac_rtx" and t_roll_rendered is not None) else None

    summary: Dict[str, Any] = {
        "task_id": args.task,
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
    report_path = out_dir / f"{args.task}_batch_results.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[{args.task}] Summary: {n_ok}/{n_total} ({summary['success_rate']*100:.1f}%) | "
        f"t_roll_rendered={summary['mean_t_roll_rendered_s']}s | t_roll_physics={summary['mean_t_roll_physics_s']}s | "
        f"capacity_gate={capacity_ok} | Report: {report_path}",
        flush=True,
    )
    for pl in planners.values():
        pl.close()
    rate = n_ok / max(n_total, 1)
    return 0 if (n_total > 0 and rate >= float(args.min_success_rate)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
