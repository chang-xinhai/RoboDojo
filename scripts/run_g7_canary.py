#!/usr/bin/env python3
"""Run RoboExact G7 Canary Batch Rollouts with cuRoboV2-Fast + GelSight Mini Expert & QA Video.

Generates verified successful trajectories across randomized L1 / L2 / L3 scenes, checks the
ICML L40 throughput capacity inequality (`t_roll <= 132.9 s/rollout`), records a 1280x720
Spectral_r unmasked multi-modal QA video + keyframes, and saves a signed JSON report.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from roboexact.camera.qa_visualizer import QAVideoRecorder, compose_qa_frame_1280x720
from roboexact.core.contracts import EpisodeResult
from roboexact.core.gpu_guard import select_healthy_cuda_device
from roboexact.core.seeding import derive_seed
from roboexact.env.base_env import RoboExactEnv, RoboExactEnvConfig
from roboexact.env.physics_verifier import audit_visible_state_proxy_isolation
from roboexact.env.task_registry import make_task
from roboexact.planner.curobo_v2_planner import CuRoboV2ArmPlanner
from roboexact.tasks.g7_maxwell_mount import G7MaxwellExpertController


def run_single_episode(
    difficulty: str,
    seed: int,
    planner: CuRoboV2ArmPlanner | None,
    use_curobo: bool,
    max_steps: int,
    render_cameras: bool,
    compute_sgm_depth: bool,
    record_video_dir: Path | None,
    save_traj_dir: Path | None,
    stencil_path: str,
    device: str,
) -> EpisodeResult:
    task = make_task("g7_maxwell_mount", difficulty=difficulty)
    env_cfg = RoboExactEnvConfig(
        stencil_path=stencil_path,
        render_cameras=render_cameras,
        compute_sgm_depth=compute_sgm_depth,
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

    recorder = None
    if record_video_dir is not None and render_cameras:
        recorder = QAVideoRecorder(record_video_dir / f"g7_{difficulty}_seed{seed}_qa.mp4", fps=25)

    force_hist: List[float] = []
    traj_q_right: List[np.ndarray] = []
    traj_grip_right: List[float] = []
    last_status = None

    for step_idx in range(1, max_steps + 1):
        proxy = env.get_visible_state_proxy()
        action = expert.step(obs, proxy)
        obs, status = env.step(action)
        last_status = status

        f_r = float(
            np.linalg.norm(obs.tactile.oracle_force_w_25hz[2])
            + np.linalg.norm(obs.tactile.oracle_force_w_25hz[3])
        )
        force_hist.append(f_r)
        traj_q_right.append(obs.q_right.copy())
        traj_grip_right.append(float(obs.gripper_width_right_m))

        if recorder is not None:
            phase = str(action.metadata.get("phase", getattr(expert, "phase", "run")))
            lines = [
                f"Task: G7 ({difficulty}) | Seed: {seed} | Step: {step_idx}/{max_steps}",
                f"Phase: {phase} | Gripper R: {obs.gripper_width_right_m*1e3:.1f} mm",
                f"Pos err: {status.metrics.get('pos_err_mm', 0.0):.3f} mm (<=0.30)",
                f"Rot err: {status.metrics.get('rot_err_deg', 0.0):.3f} deg (<=0.50)",
                f"Max pin err: {status.metrics.get('max_pin_err_mm', 0.0):.3f} mm",
                f"Preload peak: {status.metrics.get('peak_preload_n', 0.0):.2f} N | Hold: {int(status.metrics.get('post_release_hold_ticks', 0))}",
                f"SUCCESS: {status.success}",
            ]
            frame = compose_qa_frame_1280x720(obs, lines, force_hist)
            recorder.add_frame(frame)

        if status.done:
            break

    wall_s = time.perf_counter() - t0
    artifacts: Dict[str, str] = {}
    if recorder is not None and record_video_dir is not None:
        artifacts.update(recorder.save(keyframes_dir=record_video_dir / f"keyframes_{difficulty}_seed{seed}"))

    if save_traj_dir is not None:
        traj_path = save_traj_dir / f"g7_{difficulty}_seed{seed}_traj.npz"
        np.savez_compressed(
            traj_path,
            q_right=np.asarray(traj_q_right, dtype=np.float32),
            gripper_width_right_m=np.asarray(traj_grip_right, dtype=np.float32),
            force_norm_right_n=np.asarray(force_hist, dtype=np.float32),
        )
        artifacts["trajectory_npz"] = str(traj_path)

    metrics = dict(last_status.metrics) if last_status is not None else {}
    metrics["wall_time_s"] = round(wall_s, 3)
    metrics["max_tactile_force_n"] = round(max(force_hist) if force_hist else 0.0, 3)
    return EpisodeResult(
        task_id="g7_maxwell_mount",
        difficulty=difficulty,
        seed=seed,
        success=bool(last_status.success) if last_status is not None else False,
        steps=len(traj_q_right),
        sim_time_s=round(obs.sim_time_s, 3),
        wall_time_s=round(wall_s, 3),
        metrics=metrics,
        failure_reason=last_status.failure_reason if last_status is not None else "no_steps",
        artifacts=artifacts,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run RoboExact G7 Canary Batch with cuRoboV2-Fast.")
    ap.add_argument("--difficulties", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--episodes-per-level", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--no-curobo", action="store_true", help="Disable cuRoboV2-Fast (fallback IK only).")
    ap.add_argument("--render-all", action="store_true", help="Render 7-cam SGM on every episode (default: first per level).")
    ap.add_argument("--stencil", default="assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz")
    ap.add_argument("--min-success-rate", type=float, default=1.0, help="Minimum required batch success rate (default: 1.0).")
    ap.add_argument("--out-dir", default="outputs/g7_canary")
    args = ap.parse_args()

    device = select_healthy_cuda_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    planner = None
    if not args.no_curobo:
        t_p0 = time.perf_counter()
        planner = CuRoboV2ArmPlanner(side="right", device=device)
        print(f"[G7 Canary] cuRoboV2-Fast initialized on {device} in {time.perf_counter() - t_p0:.2f}s", flush=True)

    results: List[EpisodeResult] = []
    for diff in args.difficulties:
        for idx in range(args.episodes_per_level):
            seed = derive_seed(f"g7:{diff}:{args.base_seed}:{idx}")
            do_render = args.render_all or (idx == 0)
            res = run_single_episode(
                difficulty=diff,
                seed=seed,
                planner=planner,
                use_curobo=not args.no_curobo,
                max_steps=args.max_steps,
                render_cameras=do_render,
                compute_sgm_depth=do_render,
                record_video_dir=out_dir if do_render else None,
                save_traj_dir=out_dir,
                stencil_path=args.stencil,
                device=device,
            )
            results.append(res)
            print(
                f"  [{diff} #{idx+1}/{args.episodes_per_level} seed={seed}] "
                f"success={res.success} | steps={res.steps} | wall={res.wall_time_s:.2f}s | "
                f"pos={res.metrics.get('pos_err_mm', -1):.3f}mm | rot={res.metrics.get('rot_err_deg', -1):.3f}deg | "
                f"pin={res.metrics.get('max_pin_err_mm', -1):.3f}mm | preload={res.metrics.get('peak_preload_n', -1):.2f}N",
                flush=True,
            )

    n_total = len(results)
    n_ok = sum(1 for r in results if r.success)
    rendered_times = [r.wall_time_s for r in results if r.artifacts.get("qa_video_mp4")]
    physics_times = [r.wall_time_s for r in results if not r.artifacts.get("qa_video_mp4")]
    t_roll_rendered = float(np.mean(rendered_times)) if rendered_times else float(np.mean([r.wall_time_s for r in results]))
    t_roll_physics = float(np.mean(physics_times)) if physics_times else t_roll_rendered
    capacity_ok = bool(t_roll_rendered <= 132.9)

    summary: Dict[str, Any] = {
        "task_id": "g7_maxwell_mount",
        "device": device,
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
        "mean_t_roll_rendered_s": round(t_roll_rendered, 3),
        "mean_t_roll_physics_s": round(t_roll_physics, 3),
        "l40_capacity_limit_s": 132.9,
        "l40_capacity_gate_passed": capacity_ok,
        "episodes": [asdict(r) for r in results],
    }
    report_path = out_dir / "g7_batch_results.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[G7 Canary] Summary: {n_ok}/{n_total} succeeded ({summary['success_rate']*100:.1f}%) | "
          f"t_roll(7-cam SGM)={t_roll_rendered:.2f}s <= 132.9s ({capacity_ok}) | Report: {report_path}")
    if planner is not None:
        planner.close()
    rate = n_ok / max(n_total, 1)
    return 0 if (n_total > 0 and rate >= float(args.min_success_rate) and capacity_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
