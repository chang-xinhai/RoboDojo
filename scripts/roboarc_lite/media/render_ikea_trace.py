"""Render a new RTX appearance from completed target PhysX traces at their original sampled times."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render(trace, out, scenes, roboarc, app, prefix):
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from scripts.roboarc_lite.catalog import reference_for
    from scripts.roboarc_lite.media.capture import PhysXRecorder
    from task.RoboDojo.roboarc_lite.ikea.camera import frame_grid
    from task.RoboDojo.roboarc_lite.ikea.replay import dump
    from task.RoboDojo.roboarc_lite.ikea.task import IkeaTask

    launch, result, source_media = (read(trace / n) for n in ("launch.json", "result.json", "media.json"))
    if launch.get("backend") != "Isaac Sim PhysX" or result.get("source") != "official_reference":
        raise ValueError("Input must be a recorded Isaac Sim PhysX official-reference episode")
    if not result["complete_action_horizon"] and not prefix:
        raise ValueError("Use --diagnostic-prefix to render a partial validation trace")
    task = launch["task"].removeprefix("roboarc-").removesuffix("-i00")
    _, reference = reference_for(task, roboarc)
    if launch["input_sha256"] != reference["sha256"] or result.get("input_sha256", launch["input_sha256"]) != reference["sha256"]:
        raise ValueError("Published action archive differs from the recorded run")
    env = IkeaTask(task, scenes, roboarc, app, textured_floor=True)
    if (
        launch["compiled_home_sha256"] != env.release.source_state_sha
        or launch["scene_binding_sha256"] != env.release.binding["scene_digest"]
    ):
        raise ValueError("Recording and rendering need the same source scene and model home")
    inputs = {
        n: sha(trace / n)
        for n in (
            "launch.json",
            "result.json",
            "media.json",
            "camera_frames.jsonl",
            "qpos.npy",
            "qvel.npy",
            "applied.npy",
            "source_snapshot.zip",
        )
    }
    state = {n: np.load(trace / (n + ".npy"), mmap_mode="r", allow_pickle=False) for n in ("qpos", "qvel", "applied")}
    valid = result["trace_rows_valid"]
    for n, dim in (("qpos", env.model.nq), ("qvel", env.model.nv), ("applied", env.model.nu)):
        if state[n].shape[0] < valid or state[n].shape[1] != dim:
            raise ValueError(f"Invalid {n} dimensions")
    with (trace / "camera_frames.jsonl").open() as stream:
        frames = [json.loads(line) for line in stream]
    n_actions = result["action_rows_executed"]
    if result["complete_action_horizon"] and [f["control_step"] for f in frames] != frame_grid(
        n_actions, valid - n_actions - 1
    ):
        raise ValueError("Camera samples differ from the official target capture grid")
    if (
        not frames
        or frames[0]["control_step"] != 0
        or frames[-1]["control_step"] != valid - 1
        or [f["frame"] for f in frames] != list(range(len(frames)))
        or not all(0 <= f["control_step"] < valid for f in frames)
    ):
        raise ValueError("Camera and state trace indices do not cover the same recording")
    dt = env.control_dt
    out.mkdir(parents=True, exist_ok=False)
    expected = mujoco.MjData(env.model)
    ids = np.asarray(env.engine.author.rigid, dtype=int)
    max_eye = 0.0
    max_angle = 0.0
    from pxr import UsdGeom

    owners = [env.stage.GetPrimAtPath(env.engine.author.paths[i]) for i in ids]
    with PhysXRecorder(env, out, fps=source_media["preview_fps"], scale=source_media["image_scale"]) as camera:
        for logged in frames:
            row = logged["control_step"]
            sec = logged["sim_time_s"]
            if abs(row * dt - sec) > 2.0e-6:
                raise ValueError(f"Recorded physical clock diverges at row {row}")
            q = state["qpos"][row]
            # Only this target's measured state enters the scene. No solver integration or grading occurs.
            env.engine.reset(qpos=q, qvel=state["qvel"][row], ctrl=state["applied"][row], time=sec)
            env.sync_render()
            expected.qpos[:] = q
            mujoco.mj_kinematics(env.model, expected)
            cache = UsdGeom.XformCache()
            world = np.stack([np.asarray(cache.GetLocalToWorldTransform(owner)).T for owner in owners])
            max_eye = max(max_eye, float(np.linalg.norm(world[:, :3, 3] - expected.xpos[ids], axis=1).max()))
            max_angle = max(
                max_angle,
                float(
                    np.degrees(
                        (
                            Rotation.from_matrix(world[:, :3, :3]).inv()
                            * Rotation.from_quat(np.roll(expected.xquat[ids], -1, axis=1))
                        ).magnitude()
                    ).max()
                ),
            )
            camera.capture({"step": row, "physics_step": logged["physics_step"], "sim_time": sec})
        if camera.rgb.physics_elapsed != 0.0:
            raise RuntimeError("Re-render advanced the target physics clock")
    if max_eye > 1.0e-5 or max_angle > 0.002:
        raise ValueError(f"Reconstructed body pose error {max_eye} m, {max_angle} deg")
    repo = Path(__file__).resolve().parents[3]
    files = [
        p
        for name in ("scripts/roboarc_lite/media", "task/RoboDojo/roboarc_lite/ikea", "task/RoboDojo/roboarc_lite/core")
        for p in (repo / name).glob("*.py")
    ]
    detail = {
        "kind": "target_state_rerender",
        "physical_trace_dir": str(trace),
        "trace_sha256": inputs,
        "visual_code_sha256": {str(p.relative_to(repo)): sha(p) for p in sorted(files)},
        "sampled_frames": len(frames),
        "max_owner_frame_error_m": max_eye,
        "max_owner_frame_error_deg": max_angle,
        "additional_physics_substeps": 0,
        "diagnostic_prefix": not result["complete_action_horizon"],
    }
    for n in (
        "launch.json",
        "result.json",
        "qpos.npy",
        "qvel.npy",
        "applied.npy",
        "source_snapshot.zip",
        "validation.json",
    ):
        if (trace / n).is_file():
            (out / n).symlink_to(os.path.relpath(trace / n, out))
    dump(out / "render_provenance.json", detail)
    metadata = read(out / "media.json")
    metadata.update(
        capture_kind="target_state_rerender",
        render_provenance="render_provenance.json",
        physical_trace_dir=str(trace),
        physical_trace_qpos_sha256=inputs["qpos.npy"],
    )
    dump(out / "media.json", metadata)
    return detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "out", "scenes", "roboarc"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--diagnostic-prefix", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    from scripts.roboarc_lite.dependencies import use_ikea_compiler

    use_ikea_compiler(args.scenes)
    from isaacsim import SimulationApp

    device = int(os.environ.get("ROBOARC_ISAAC_GPU", 0))
    runtime_args = ["--/physics/numThreads=1", "--/renderer/multiGpu/enabled=false", f"--/renderer/activeGpu={device}"]
    if cache := os.environ.get("ROBOARC_SHADER_CACHE"):
        runtime_args.append(f"--/rtx/shaderDb/driverShaderCachePath={Path(cache).resolve()}")
    app = SimulationApp(
        dict(
            headless=True,
            width=512,
            height=288,
            multi_gpu=False,
            create_new_stage=False,
            disable_viewport_updates=True,
            limit_cpu_threads=3,
            active_gpu=device,
            physics_gpu=int(os.environ.get("ROBOARC_PHYSICS_GPU", device)),
            extra_args=runtime_args,
        )
    )
    failed = True
    try:
        detail = render(
            args.trace.resolve(),
            args.out.resolve(),
            args.scenes.resolve(),
            args.roboarc.resolve(),
            app,
            args.diagnostic_prefix,
        )
        print(json.dumps({k: v for k, v in detail.items() if not isinstance(v, dict)}), flush=True)
        failed = False
    except Exception:
        import traceback

        traceback.print_exc()
    finally:
        app.close(exit_code=int(failed))


if __name__ == "__main__":
    main()
