#!/usr/bin/env python3
"""Record matched L3 real NVIDIA Isaac Sim 6.2 RTX (FAIL, SUCCESS) showcase HDF5 pairs.

Boots Isaac Sim 6.2 RTX + Bimanual cuRoboV2-Fast ONCE per GPU and records:
  1. Dramatic FAIL ablation episode (e.g. Open-Loop 6-vial domino crash, Unbraced +22° trunnion tip,
     Wrong-Hole spin-in-place & 15 N pop-out, Unkeyed 20 N tenon ejection)
  2. Flagship SUCCESS episode (full closed-loop tactile + bimanual physical completion)

Both episodes use the EXACT same L3 random seed, camera rig (Option B: 7 raw commercial streams +
QA Studio Overview + 4x 240x180 GelSight Mini), and lossless HDF5 schema for side-by-side MP4 &
Rerun `.rrd` replay.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from scripts.run_task_batch import save_bimanual_keyframe_mosaic


def _find_f1_seed_with_true_slot(target_slot: int = 2, start_seed: int = 20261215) -> int:
    """Deterministically find an L3 seed whose F1 hidden true_slot matches `target_slot`."""
    from pathlib import Path as _P
    import yaml
    from roboexact.tasks.f1_fairing_hex_fastener import assets as f1_assets

    cfg = yaml.safe_load((_P(f1_assets.__file__).with_name("task.yaml")).read_text(encoding="utf-8"))
    bounds = cfg["difficulty"]["L3"]
    for s in range(start_seed, start_seed + 64):
        rng = np.random.default_rng(s)
        if int(f1_assets.sample_poses(rng, bounds)["true_slot"]) == target_slot:
            return s
    return start_seed


def _record_one_episode(
    *,
    task,
    expert,
    seed: int,
    max_steps: int,
    out_hdf5: Path,
    keyframes_dir: Path,
    tag_prefix: str,
    stencil_path: str,
    device: str,
    render_backend: str,
    stop_on_done: bool = True,
    post_done_extra_steps: int = 0,
) -> Dict[str, Any]:
    from roboexact.core.contracts import ActionPacket
    from roboexact.env.base_env import RoboExactEnv, RoboExactEnvConfig
    from roboexact.env.physics_verifier import audit_visible_state_proxy_isolation
    from roboexact.io.hdf5_recorder import HDF5EpisodeRecorder

    render_cameras = render_backend != "none"
    env_cfg = RoboExactEnvConfig(
        stencil_path=stencil_path,
        render_cameras=render_cameras,
        render_backend=render_backend,
        include_overview_cam=True,
        compute_sgm_depth=False,
        device=device,
    )
    env = RoboExactEnv(task=task, cfg=env_cfg)
    t0 = time.perf_counter()
    obs, proxy = env.reset(seed=seed)
    iso_ok, iso_violations = audit_visible_state_proxy_isolation(proxy)
    if not iso_ok:
        raise RuntimeError(f"VisibleStateProxy isolation violated for {task.task_id}: {iso_violations}")
    expert.reset()

    out_hdf5.parent.mkdir(parents=True, exist_ok=True)
    cal = {
        "rig_spec": env.rig_spec.summary_dict(),
        "visible_staging_proxy": {
            "task_id": proxy.task_id,
            "difficulty": proxy.difficulty,
            "visible_objects": dict(proxy.visible_objects),
        },
    }
    hdf5_rec = HDF5EpisodeRecorder(
        out_path=out_hdf5,
        task_id=task.task_id,
        difficulty=task.difficulty,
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
    done_countdown: Optional[int] = None

    try:
        for step_idx in range(1, max_steps + 1):
            proxy = env.get_visible_state_proxy()
            obs_pre = obs
            overview_pre = env.last_overview_rgb
            poses_pre = env.get_tracked_body_poses()
            status_pre = cur_status

            action = expert.step(obs_pre, proxy)
            last_action = action

            hdf5_rec.append_step(
                obs=obs_pre,
                action=action,
                status=status_pre,
                tracked_body_poses=poses_pre,
                overview_rgb=overview_pre,
            )

            phase = str(action.metadata.get("phase", getattr(expert, "phase", f"step_{step_idx}")))
            if render_cameras and step_idx == 1:
                snap_idx += 1
                save_bimanual_keyframe_mosaic(
                    keyframes_dir / f"{tag_prefix}_{snap_idx:02d}_start.png",
                    obs_pre,
                    overview_pre,
                    f"{tag_prefix} (seed={seed}) | Step 0 | Phase={phase}",
                )
                seen_phases.add(phase)

            obs, cur_status = env.step(action)
            n_steps = step_idx
            f_all = float(np.linalg.norm(obs.tactile.oracle_force_w_25hz, axis=-1).sum())
            max_tac_force = max(max_tac_force, f_all)

            is_final = False
            if stop_on_done and cur_status.done:
                if done_countdown is None:
                    done_countdown = int(post_done_extra_steps)
                if done_countdown <= 0:
                    is_final = True
                else:
                    done_countdown -= 1
            elif step_idx == max_steps:
                is_final = True

            if render_cameras:
                want_snap = (
                    (phase not in seen_phases and f_all > 0.8 and snap_idx < 5)
                    or is_final
                )
                if want_snap:
                    snap_idx += 1
                    seen_phases.add(phase)
                    tag = ("final_success" if cur_status.success else "final_fail") if is_final else phase.lower()[:22]
                    m_str = " | ".join(
                        f"{k}={v:.2f}" for k, v in list(cur_status.metrics.items())[:4] if isinstance(v, (int, float))
                    )
                    save_bimanual_keyframe_mosaic(
                        keyframes_dir / f"{tag_prefix}_{snap_idx:02d}_{tag}.png",
                        obs,
                        env.last_overview_rgb,
                        f"{tag_prefix} | Step {step_idx} | Phase={phase} | {m_str} | SUCCESS={cur_status.success}",
                    )

            if is_final:
                break

        if last_action is not None:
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
        hdf5_rec.finalize(success=bool(cur_status.success), final_metrics=metrics)
    finally:
        hdf5_rec.close()

    return {
        "tag": tag_prefix,
        "task_id": task.task_id,
        "difficulty": task.difficulty,
        "seed": seed,
        "success": bool(cur_status.success),
        "steps": n_steps,
        "wall_time_s": round(wall_s, 3),
        "hdf5": str(out_hdf5),
        "failure_reason": cur_status.failure_reason,
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in cur_status.metrics.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Record matched L3 RTX (FAIL, SUCCESS) showcase pairs.")
    ap.add_argument(
        "--task",
        required=True,
        choices=[
            "c4_overcenter_latch_vial",
            "g1_planetary_gearbox",
            "f1_fairing_hex_fastener",
            "f5_blind_dovetail_wedge",
        ],
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--render-backend", default="isaac_rtx", choices=["isaac_rtx", "warp_raycast", "none"])
    ap.add_argument("--stencil", default="assets/stencils/gelsight_mini_4p25mm_32x24_nu045.flashtac.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default="both", choices=["both", "fail", "success"])
    args = ap.parse_args()

    if args.render_backend == "isaac_rtx":
        from roboexact.camera.isaac_rtx_renderer import ensure_isaac_sim_app

        ensure_isaac_sim_app(device=args.device)

    from roboexact.planner.curobo_v2_planner import CuRoboV2ArmPlanner

    planner_dev = "cuda:0" if (args.render_backend == "isaac_rtx" and str(args.device).startswith("cuda")) else args.device
    t_p0 = time.perf_counter()
    planners = {
        "left": CuRoboV2ArmPlanner(side="left", device=planner_dev),
        "right": CuRoboV2ArmPlanner(side="right", device=planner_dev),
    }
    print(f"[ShowcasePair {args.task}] Bimanual cuRoboV2-Fast ready on {planner_dev} in {time.perf_counter() - t_p0:.2f}s", flush=True)

    out_dir = Path(args.out_dir)
    kf_dir = out_dir / "keyframes"
    out_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "c4_overcenter_latch_vial":
        from roboexact.tasks.c4_overcenter_latch_vial.env import C4OvercenterLatchVialTask
        from roboexact.tasks.c4_overcenter_latch_vial.expert_controller import C4OvercenterExpertController

        short = "c4"
        seed = 1618382766
        fail_spec = (
            C4OvercenterLatchVialTask(difficulty="L3", terminate_on_vial_break=False),
            C4OvercenterExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                enable_cliff_arrest=False,
                enable_left_brace=True,
            ),
            165,
            False,
            0,
        )
        ok_spec = (
            C4OvercenterLatchVialTask(difficulty="L3", terminate_on_vial_break=True),
            C4OvercenterExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                enable_cliff_arrest=True,
                enable_left_brace=True,
            ),
            240,
            True,
            0,
        )
    elif args.task == "g1_planetary_gearbox":
        from roboexact.tasks.g1_planetary_gearbox.env import G1PlanetaryGearboxTask
        from roboexact.tasks.g1_planetary_gearbox.expert_controller import G1PlanetaryExpertController

        short = "g1"
        seed = 292985430
        fail_spec = (
            G1PlanetaryGearboxTask(difficulty="L3"),
            G1PlanetaryExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                enable_left_brace=False,
                showcase_wobble_demo=False,
            ),
            310,
            True,
            15,
        )
        ok_spec = (
            G1PlanetaryGearboxTask(difficulty="L3"),
            G1PlanetaryExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                enable_left_brace=True,
                showcase_wobble_demo=True,
            ),
            360,
            True,
            0,
        )
    elif args.task == "f1_fairing_hex_fastener":
        from roboexact.tasks.f1_fairing_hex_fastener.env import F1FairingHexFastenerTask
        from roboexact.tasks.f1_fairing_hex_fastener.expert_controller import F1FairingHexExpertController

        short = "f1"
        seed = _find_f1_seed_with_true_slot(target_slot=2, start_seed=20261215)
        fail_spec = (
            F1FairingHexFastenerTask(difficulty="L3", force_pullout_demo=True),
            F1FairingHexExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                blind_guess_slot=0,
            ),
            360,
            True,
            10,
        )
        ok_spec = (
            F1FairingHexFastenerTask(difficulty="L3", force_pullout_demo=False),
            F1FairingHexExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                blind_guess_slot=None,
            ),
            540,
            True,
            0,
        )
    else:  # f5_blind_dovetail_wedge
        from roboexact.tasks.f5_blind_dovetail_wedge.env import F5BlindDovetailWedgeTask
        from roboexact.tasks.f5_blind_dovetail_wedge.expert_controller import F5BlindDovetailExpertController

        short = "f5"
        seed = 2060367967
        fail_spec = (
            F5BlindDovetailWedgeTask(difficulty="L3", force_pullout_without_wedge=True),
            F5BlindDovetailExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                skip_wedge=True,
            ),
            300,
            False,
            0,
        )
        ok_spec = (
            F5BlindDovetailWedgeTask(difficulty="L3", force_pullout_without_wedge=False),
            F5BlindDovetailExpertController(
                left_planner=planners["left"],
                right_planner=planners["right"],
                use_curobo=True,
                skip_wedge=False,
            ),
            540,
            True,
            0,
        )

    summary_path = out_dir / f"{short}_pair_summary.json"
    results = json.loads(summary_path.read_text(encoding="utf-8")) if (args.only != "both" and summary_path.is_file()) else {}
    pairs = [("fail", fail_spec), ("success", ok_spec)]
    if args.only != "both":
        pairs = [p for p in pairs if p[0] == args.only]
    for label, spec in pairs:
        task_obj, exp_obj, max_steps, stop_done, extra_steps = spec
        res = _record_one_episode(
            task=task_obj,
            expert=exp_obj,
            seed=seed,
            max_steps=max_steps,
            out_hdf5=out_dir / f"{short}_L3_{label}.hdf5",
            keyframes_dir=kf_dir,
            tag_prefix=f"{short}_L3_{label}",
            stencil_path=args.stencil,
            device=args.device,
            render_backend=args.render_backend,
            stop_on_done=stop_done,
            post_done_extra_steps=extra_steps,
        )
        results[label] = res
        print(
            f"  [ShowcasePair {short.upper()} {label.upper()}] success={res['success']} | "
            f"steps={res['steps']} | wall={res['wall_time_s']}s | metrics={res['metrics']}",
            flush=True,
        )

    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[ShowcasePair {short.upper()}] Saved summary -> {summary_path}", flush=True)

    for pl in planners.values():
        pl.close()

    if args.only == "fail":
        return 0 if results["fail"]["success"] is False else 1
    if args.only == "success":
        return 0 if results["success"]["success"] is True else 1
    ok = (results["fail"]["success"] is False) and (results["success"]["success"] is True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
