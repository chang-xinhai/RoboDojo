"""Replay a published joint trajectory in Isaac Sim and record synchronized RTX RGB views."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")
    temporary.replace(path)


def run_identity(manifest):
    instance = Path(manifest["instance"])
    parameters = json.loads((instance / "instance.json").read_text())
    return dict(
        task=instance.name.rsplit("-i", 1)[0],
        instance_id=instance.name,
        backend=manifest["backend"],
        control_hz=parameters["control_hz"],
        seed=parameters["seed"],
        reference=dict(path=manifest["trajectory"], sha256=manifest["trajectory_sha256"]),
    )


def result_record(manifest):
    identity = run_identity(manifest)
    end = manifest["final_status"]
    exhausted = manifest["executed_rows"] == manifest["input_rows"]
    return dict(
        task=identity["task"],
        instance_id=identity["instance_id"],
        backend=manifest["backend"],
        reference_sha256=manifest["trajectory_sha256"],
        source="official_reference",
        input_rows=manifest["input_rows"],
        executed_rows=manifest["executed_rows"],
        complete_reference_or_terminal=exhausted or end["status"] != "running",
        status=end["status"],
        grade=end["grade"],
        failure=end["failure"],
        metrics=end["metrics"],
        sim_time_s=end["sim_time_s"],
        termination="reference_exhausted" if end["status"] == "running" and exhausted else end["status"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--roboarc", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", default="buzz_wire_3d")
    parser.add_argument("--camera-stride", type=int)
    parser.add_argument("--scale", type=float, default=0.5, help="Scale both dimensions of the original image sensor")
    parser.add_argument("--adapter", choices=("buzz-wire", "generic"), default="buzz-wire")
    parser.add_argument(
        "--state-keys",
        nargs="*",
        default=None,
        help="Additional per-control state fields. Buzz wire defaults to the robot and wand.",
    )
    parser.add_argument(
        "--no-state-trace",
        action="store_true",
        help="Omit the separate per-control trace when an existing physics runner archives it",
    )
    args = parser.parse_args()
    with np.load(args.trajectory, allow_pickle=False) as archive:
        actions = np.asarray(archive["actions"])
    if (
        actions.ndim != 2
        or not len(actions)
        or not np.isfinite(actions).all()
        or (args.camera_stride is not None and args.camera_stride < 1)
    ):
        raise ValueError("Expected finite joint commands and a positive capture stride")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    from isaacsim import SimulationApp

    extra_args = ["--/app/asyncRendering=false", "--/physics/numThreads=1", "--/renderer/multiGpu/enabled=false"]
    if directory := os.environ.get("ROBOARC_SHADER_CACHE"):
        cache = Path(directory).resolve()
        cache.mkdir(parents=True, exist_ok=True)
        extra_args.append(f"--/rtx/shaderDb/driverShaderCachePath={cache}")
    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "disable_viewport_updates": True,
            "limit_cpu_threads": 3,
            "renderer": "RayTracedLighting",
            "width": 640,
            "height": 480,
            "extra_args": extra_args,
        }
    )
    failed = True
    try:
        from scripts.roboarc_lite.media.capture import PhysXRecorder, reference_stride
        from src.buzz_wire_capture.record import dumps

        if args.adapter == "generic":
            from task.RoboDojo.roboarc_lite.core import FrozenPhysXTask as cls
        else:
            from task.RoboDojo.task_registry import load_task_class

            _, cls = load_task_class(args.task)
        selected_fields = args.state_keys
        if selected_fields is None:
            selected_fields = (
                ["joint_positions", "tcp_pose_wxyz", "wand_pose_wxyz", "grasp_active"]
                if args.adapter == "buzz-wire"
                else []
            )
        task = cls(args.instance.resolve(), args.roboarc.resolve(), app)
        with ExitStack() as stack:
            stack.callback(task.close)
            obs = task.reset()
            rig = task.describe()
            if args.adapter == "buzz-wire":
                from src.buzz_wire_capture.visual_assets import bind_visual_assets

                visuals = bind_visual_assets(task, args.instance / "source_visuals", explicit=True)
            else:
                visuals = None
            cameras = rig["cameras"]
            stride = args.camera_stride or reference_stride(1.0 / float(rig["control_dt"]), len(actions))
            fps = 12
            rig_rgb = stack.enter_context(PhysXRecorder(task, out, fps, args.scale))
            states = None if args.no_state_trace else stack.enter_context((out / "states.jsonl").open("x", buffering=1))
            manifest = dict(
                backend="Isaac Sim PhysX + RTX",
                instance=str(args.instance.resolve()),
                task=args.task,
                trajectory=str(args.trajectory.resolve()),
                trajectory_sha256=hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
                fixture_sha256=hashlib.sha256((args.instance / "instance.json").read_bytes()).hexdigest(),
                checkout=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
                input_rows=len(actions),
                camera_stride_control_steps=stride,
                camera_names=list(cameras),
                rgb_streams={n: n + ".mp4" for n in cameras},
                nominal_video_fps=fps,
                image_scale=args.scale,
                camera_specs=cameras,
                visual_binding=visuals,
            )
            write_json(out / "provenance.json", manifest)
            write_json(out / "launch.json", run_identity(manifest))
            count = 0
            while True:
                step = int(obs["step"])
                terminal = obs["status"] != "running" or step == len(actions)
                if states is not None:
                    states.write(
                        dumps({k: obs[k] for k in ["step", "sim_time", "status", "grade", *selected_fields]}) + "\n"
                    )
                if step % stride == 0 or terminal:
                    rig_rgb.capture(obs)
                    count += 1
                if terminal:
                    break
                obs = task.step(actions[step])
                if obs["step"] % 500 == 0:
                    print(f"step={obs['step']} sim={obs['sim_time']:.4f}s", flush=True)
            manifest.update(
                executed_rows=step,
                image_frames_per_camera=count,
                final_status=dict(
                    status=obs["status"],
                    grade=obs["grade"],
                    failure=obs["failure"],
                    sim_time_s=obs["sim_time"],
                    metrics=obs["metrics"],
                ),
            )
        write_json(out / "result.json", result_record(manifest))
        write_json(out / "manifest.json", manifest)
        failed = False
    finally:
        if failed:
            import traceback

            (out / "error.txt").write_text(traceback.format_exc())
            traceback.print_exc()
        app.close(exit_code=int(failed))


if __name__ == "__main__":
    main()
