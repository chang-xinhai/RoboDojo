"""Run one fresh privileged 3D buzz-wire policy episode on Isaac Sim 6.2."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance", required=True, type=Path, help="Frozen RoboARC instance directory")
    p.add_argument("--roboarc", required=True, type=Path)
    p.add_argument(
        "--visual-assets",
        type=Path,
        help="Byte-verified visual cache for this instance (default: <instance>/source_visuals)",
    )
    p.add_argument("--calibration", required=True, type=Path, help="Parent directory of gelsight_r15_data")
    p.add_argument("--out", required=True, type=Path, help="New trial directory")
    p.add_argument("--policy", required=True, type=Path, help="Python module exporting Agent(description)")
    p.add_argument(
        "--policy-asset",
        action="append",
        type=Path,
        default=[],
        help="Additional policy input copied into policy_assets/ and hashed at launch (repeatable)",
    )
    p.add_argument("--max-steps", type=int, default=2400)
    p.add_argument(
        "--tactile-force-method",
        choices=("sdk_anchor_v2", "nearest_point_v1"),
        default="sdk_anchor_v2",
        help="Spatial model for simulated force taxels; historical captures use nearest_point_v1",
    )
    p.add_argument("--camera-stride", type=int, default=4, help="Control ticks per synchronized sensor frame")
    return p.parse_args()


def policy_class(path):
    spec = importlib.util.spec_from_file_location("buzz_wire_episode_policy", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Agent


def checkout_commit(path):
    """A standalone recording archive or external dependency may have no checkout."""
    if not (path / ".git").exists():
        return None
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def get_joint_action(task, action):
    import numpy as np

    if isinstance(action, dict):
        pose = np.asarray(action["tcp_pose_wxyz"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Invalid Cartesian pose")
        seed = action.get("ik_seed")
        if seed is not None:
            seed = np.asarray(seed, dtype=float)
            if seed.shape != (7,) or not np.isfinite(seed).all():
                raise ValueError("An IK seed must contain seven finite joint positions")
        joints = task.ik(pose[:3], pose[3:], seed=seed)
        command = np.r_[np.asarray(joints).reshape(-1)[:7], float(action["gripper"])]
    else:
        command = np.asarray(action, dtype=float)
    if command.shape != (8,) or not np.isfinite(command).all():
        raise ValueError("Invalid joint command")
    return command


def main():
    args = arguments()
    import numpy as np

    from src.buzz_wire_capture.record import EpisodeRecorder, dumps

    if args.camera_stride < 1 or args.max_steps < 1:
        raise ValueError("Positive --camera-stride and --max-steps required")
    if len({path.name for path in args.policy_asset}) != len(args.policy_asset):
        raise ValueError("Policy asset filenames must be unique")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    policy_copy = out / "policy.py"
    shutil.copyfile(args.policy, policy_copy)
    policy_assets = {}
    if args.policy_asset:
        asset_dir = out / "policy_assets"
        asset_dir.mkdir()
        for original in args.policy_asset:
            copy = asset_dir / original.name
            shutil.copyfile(original, copy)
            policy_assets[original.name] = hashlib.sha256(copy.read_bytes()).hexdigest()
    collision_core = ROOT / "task/RoboDojo/roboarc_lite/core"
    files = [
        *sorted((ROOT / "task/RoboDojo/buzz_wire").glob("*.py")),
        *sorted((ROOT / "src/buzz_wire_capture").glob("*.py")),
        ROOT / "src/__init__.py",
        *(
            collision_core / name
            for name in (
                "__init__.py",
                "mesh_frames.py",
                "mesh_frame_aliases.json",
                "convex_envelopes.py",
                "convex_envelope_index.json",
                "convex_envelope_cells.json",
            )
        ),
        ROOT / "scripts/robodojo.sh",
        ROOT / "task/RoboDojo/task_registry.py",
        ROOT / "task/RoboDojo/tasks/buzz_wire_3d.py",
        ROOT / "task/RoboDojo/config/buzz_wire_3d.yml",
    ]
    frozen_source = out / "source_snapshot.zip"
    with zipfile.ZipFile(frozen_source, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT))
    request = dict(
        argv=sys.argv,
        model_policy_source=str(args.policy.resolve()),
        policy_sha256=hashlib.sha256(policy_copy.read_bytes()).hexdigest(),
        policy_assets_sha256=policy_assets,
        source_snapshot_sha256=hashlib.sha256(frozen_source.read_bytes()).hexdigest(),
        instance_sha256=hashlib.sha256((args.instance / "instance.json").read_bytes()).hexdigest(),
        commits={
            key: checkout_commit(folder)
            for key, folder in [
                ("roboexact", ROOT),
                ("roboarc", args.roboarc),
                ("isaaclab", ROOT / "third_party/IsaacLab"),
            ]
        },
        versions={k: importlib.metadata.version(k) for k in ("isaacsim", "mujoco", "torch", "h5py")},
        calibration_sha256={
            key: hashlib.sha256((args.calibration / "gelsight_r15_data" / key).read_bytes()).hexdigest()
            for key in ("bg.jpg", "polycalib.npz")
        },
    )
    (out / "launch.json").write_text(dumps(request))
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "width": 640,
            "height": 480,
            "multi_gpu": False,
            "extra_args": ["--/app/asyncRendering=false"],
        }
    )
    recorder = rig = task = None
    try:
        import omni.physx

        from src.buzz_wire_capture.force_grid import PadForceGrid
        from src.buzz_wire_capture.sensors import CameraRig, check_finger_poses, check_wrist_pose
        from task.RoboDojo.task_registry import load_task_class

        _, task_class = load_task_class("buzz_wire_3d")
        task = task_class(args.instance.resolve(), args.roboarc.resolve(), app)
        import mujoco

        compiler = mujoco.mj_versionString()
        library = Path(mujoco.__file__).parent / f"libmujoco.so.{compiler}"
        request["model_compiler"] = dict(
            runtime_version=compiler,
            python_version=mujoco.__version__,
            distribution_version=request["versions"]["mujoco"],
            packaged_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest() if library.is_file() else None,
        )
        request["versions"]["mujoco"] = compiler
        (out / "launch.json").write_text(dumps(request))
        task.reset()
        description = task.describe()
        from src.buzz_wire_capture.visual_assets import bind_visual_assets

        description["visual_binding"] = bind_visual_assets(
            task, args.visual_assets or args.instance / "source_visuals", explicit=args.visual_assets is not None
        )
        (out / "scene.json").write_text(dumps(description))
        agent = policy_class(policy_copy)(description)
        rig = CameraRig(task, args.calibration)
        force_grid = PadForceGrid(task, description["tactile_mounts"], args.tactile_force_method)
        task.contact_observer = force_grid.sample
        for mount in rig.description["tactile"].values():
            mount["physical_force_projection"] = dict(
                resolution=[force_grid.cols, force_grid.rows],
                width_m=mount["physical_pad_width_m"],
                height_m=mount["physical_pad_height_m"],
                face_tolerance_m=force_grid.face_tolerance_m,
                source="PhysX contact forces in moving pad frame, interval mean normal and shear magnitudes (N)",
                method=args.tactile_force_method,
                force_components=(
                    "Normal and shear are the sum of per-impulse pad-axis magnitudes over the window. "
                    "Normal points and friction anchors each use their native world position."
                    if args.tactile_force_method == "sdk_anchor_v2"
                    else "Each anchor is assigned once to its nearest normal point before projection."
                ),
                clock="integrated over every solver substep since preceding optical frame",
                raw_points="trajectory.jsonl contacts[].pad_contacts",
                raw_anchors="trajectory.jsonl contacts[].patch_friction_anchors[].pad_contacts"
                if args.tactile_force_method == "sdk_anchor_v2"
                else None,
            )
        (out / "sensors.json").write_text(dumps(rig.description))
        control_dt = float(description["control_dt"])
        recorder = EpisodeRecorder(out, 1 / (args.camera_stride * control_dt))
        # Unobserved positive-duration PhysX advancement during a camera capture
        # would invalidate timing, contact coverage and the grader.
        physics_elapsed = [0.0]

        def clock(dt):
            physics_elapsed[0] += float(dt)

        binding = omni.physx.get_physx_interface().subscribe_physics_on_step_events(clock, False, 0)

        def capture(obs):
            before = physics_elapsed[0]
            if obs["step"] == 0:
                task.robot.simview.update_articulations_kinematic()
                omni.physx.get_physx_interface().update_transformations(True, True)
                task.render()
            images, info = rig.capture()
            check_wrist_pose(obs, description["cameras"]["wrist"], info["wrist"])
            check_finger_poses(task, rig.description["tactile"], info)
            if physics_elapsed[0] - before > 1e-9:
                raise RuntimeError("Camera capture advanced physics outside the task clock")
            force_grid.observation(obs["sim_time"], images, info)
            recorder.frame(obs, images, info)

        obs = task.observe()
        recorder.row(obs, None, None, None, [])
        capture(obs)
        # Finish the current control tick and close all sensor streams when a
        # human or model reviewer ends a stalled attempt.
        stop = []

        def request_stop(signum, frame):
            stop.append(signal.Signals(signum).name)

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        joint_targets = []
        start = time.monotonic()
        for k in range(1, args.max_steps + 1):
            if obs["status"] != "running" or stop:
                break
            action = agent.act(obs)
            command = get_joint_action(task, action)
            task.step(command)
            joint_targets.append(command.copy())
            obs = task.observe()
            recorder.row(
                obs,
                action,
                obs["action"],
                getattr(agent, "decision", None),
                task.last_contacts,
                requested_joints=command,
            )
            if k % args.camera_stride == 0 or obs["status"] != "running" or k == args.max_steps or stop:
                capture(obs)
            if k % 40 == 0:
                print(f"step={k} sim={obs['sim_time']:.3f} status={obs['status']}", flush=True)
        result = dict(
            backend="Isaac Sim / PhysX / RTX",
            physics_step_seconds_after_reset=physics_elapsed[0],
            step=obs["step"],
            sim_time=obs["sim_time"],
            status=obs["status"],
            grade=obs["grade"],
            failure=obs.get("failure"),
            metrics=obs.get("metrics"),
            frames=recorder.nframe,
            elapsed_wall_seconds=time.monotonic() - start,
            camera_stride=args.camera_stride,
            termination="reviewer_stop" if stop else ("step_limit" if obs["status"] == "running" else obs["status"]),
            stop_signal=stop[:1],
        )
        np.savez_compressed(
            out / "trajectory.npz",
            actions=np.asarray(joint_targets),
            task="buzz_wire_3d",
            variation_id=description["variation_id"],
            scene_seed=description["seed"],
            appearance_seed=description["appearance_seed"],
            backend="Isaac Sim PhysX",
        )
        (out / "result.json").write_text(dumps(result))
        print(dumps(result), flush=True)
        del binding
    finally:
        if recorder is not None:
            recorder.close()
        if rig is not None:
            rig.close()
        if task is not None and hasattr(task, "close"):
            task.close()
        failed = sys.exc_info()[0] is not None
        if failed:
            import traceback

            (out / "error.txt").write_text(traceback.format_exc())
            traceback.print_exc()
        app.close(exit_code=int(failed))


if __name__ == "__main__":
    main()
