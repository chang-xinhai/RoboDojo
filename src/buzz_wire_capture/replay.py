"""Independently grade a saved Isaac joint-command trajectory in a fresh process."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True, type=Path)
    parser.add_argument("--roboarc", required=True, type=Path)
    parser.add_argument("--visual-assets", type=Path, help="Bind the recorded released GLB assets before replay")
    parser.add_argument("--trajectory", required=True, type=Path, help="Episode control JSONL or NPZ with actions")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256()
    if args.trajectory.suffix == ".npz":
        with np.load(args.trajectory, allow_pickle=False) as archive:
            actions = np.asarray(archive["actions"])
    else:
        with args.trajectory.open() as stream:
            actions = np.array(
                [
                    item["requested_joint_targets"]
                    for item in map(json.loads, stream)
                    if item["applied_action"] is not None
                ],
                dtype=np.float64,
            )
    if actions.ndim != 2 or actions.shape[1] != 8 or not np.all(np.isfinite(actions)):
        raise ValueError("Expected a finite N by 8 joint command array")
    with args.trajectory.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    args.out.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "disable_viewport_updates": True,
            "create_new_stage": False,
            "multi_gpu": False,
            "renderer": "RayTracedLighting",
            "width": 320,
            "height": 240,
            "limit_cpu_threads": 3,
            "extra_args": ["--/physics/numThreads=1", "--/renderer/multiGpu/enabled=false"],
        }
    )
    failed = True
    try:
        from src.buzz_wire_capture.record import dumps
        from task.RoboDojo.task_registry import load_task_class

        task_class = load_task_class("buzz_wire_3d")[1]
        env = task_class(args.instance.resolve(), args.roboarc.resolve(), app)
        env.reset()
        visuals = None
        if args.visual_assets:
            from src.buzz_wire_capture.visual_assets import bind_visual_assets

            visuals = bind_visual_assets(env, args.visual_assets.resolve(), explicit=True)
        obs = env.observe()
        peak_route, grasp_steps = 0.0, 0
        with (args.out / "states.jsonl").open("x") as states:
            for action in actions:
                if obs["status"] != "running":
                    break
                obs = env.step(action)
                route = obs["metrics"].get("route_cursor_m")
                if route is not None:
                    peak_route = max(peak_route, float(route))
                grasp_steps += int(obs["grasp_active"])
                state = {
                    name: obs[name]
                    for name in (
                        "step",
                        "sim_time",
                        "joint_positions",
                        "tcp_pose_wxyz",
                        "wand_pose_wxyz",
                        "grasp_active",
                        "grade",
                        "status",
                    )
                }
                state["route_cursor_m"] = route
                states.write(dumps(state) + "\n")
        result = dict(
            trajectory_sha256=digest.hexdigest(),
            input_actions=len(actions),
            executed_actions=obs["step"],
            sim_time=obs["sim_time"],
            status=obs["status"],
            grade=obs["grade"],
            failure=obs["failure"],
            metrics=obs["metrics"],
            peak_route_cursor_m=peak_route,
            grasp_active_control_steps=grasp_steps,
            visual_binding=visuals,
            backend="Isaac Sim PhysX",
            source=str(args.trajectory.resolve()),
        )
        (args.out / "result.json").write_text(dumps(result))
        print(dumps(result), flush=True)
        env.close()
        failed = False
    finally:
        if failed:
            import traceback

            (args.out / "error.txt").write_text(traceback.format_exc())
            traceback.print_exc()
        app.close(exit_code=int(failed))


if __name__ == "__main__":
    main()
