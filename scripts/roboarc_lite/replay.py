"""Replay seed-zero controls on a fresh PhysX task and capture the original grader's result."""

import argparse
from contextlib import nullcontext, suppress
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

from scripts.roboarc_lite.catalog import file_sha256, load_catalog, puzzle_files, reference_entry, verify_puzzle
from scripts.roboarc_lite.dependencies import MJCF_SHA256, mapped_model_compilers
from scripts.roboarc_lite.media.capture import reference_stride
from scripts.roboarc_lite.source_identity import source_identity


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(load_catalog()["reference"]))
    parser.add_argument("--roboarc", required=True, type=Path)
    parser.add_argument("--instances", required=True, type=Path, help="Directory of frozen puzzle instances")
    parser.add_argument("--out", required=True, type=Path, help="Fresh output directory")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--trajectory", type=Path, help="Replay a supplied controller submission")
    inputs.add_argument("--reference-mode", choices=("privileged", "standard"), default="privileged",
                        help="Choose the published input trajectory. IKEA shares one trajectory across modes.")
    parser.add_argument("--scenes", type=Path, help="IKEA scene root extracted from the published IKEA image")
    parser.add_argument("--max-steps", type=int, help="Run only a prefix for diagnosis")
    parser.add_argument("--no-video", action="store_true", help="Physics-only diagnostic")
    parser.add_argument(
        "--contact-wrenches", action="store_true", help="Save solver contact and friction impulses for every substep"
    )
    parser.add_argument("--ikea-sampled-usd", action="store_true",
                        help="For IKEA, publish physical poses to USD only when a camera captures them")
    args = parser.parse_args()
    if args.ikea_sampled_usd and not args.task.startswith("ikea-"):
        parser.error("--ikea-sampled-usd applies to IKEA task replays")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    return args


def jsonable(item):
    if hasattr(item, "tolist"):
        return item.tolist()
    raise TypeError(type(item).__name__)


def dump(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, default=jsonable, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_result(out, result):
    dump(out / "result.json", result)
    summary = {key: value for key, value in result.items() if key != "metrics"}
    # A detached log reader can close its pipe after the run has been saved.
    with suppress(BrokenPipeError):
        print(json.dumps(summary, default=jsonable), flush=True)


def code_identity(root, out):
    files = sorted(
        {
            p
            for folder in [
                "scripts/roboarc_lite",
                "task/RoboDojo/roboarc_lite",
                "task/RoboDojo/buzz_wire",
                "src/buzz_wire_capture",
            ]
            for p in (root / folder).rglob("*.py")
        }
        | {
            root / name
            for name in (
                "scripts/roboarc_lite/lite.json",
                "scripts/roboarc_lite/examples/corrected/blanket-fold-04-materials.zip",
                "task/RoboDojo/roboarc_lite/deformable/wire_splicing_01_birth.npz",
                "task/RoboDojo/roboarc_lite/core/convex_envelope_index.json",
                "task/RoboDojo/roboarc_lite/core/mesh_frame_aliases.json",
                "task/RoboDojo/roboarc_lite/core/convex_envelope_cells.json",
                "src/__init__.py",
                "task/RoboDojo/task_registry.py",
                "task/RoboDojo/tasks/roboarc_lite.py",
                "task/RoboDojo/tasks/buzz_wire_3d.py",
            )
        }
    )
    hashes = {}
    with zipfile.ZipFile(out / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in files:
            name = str(p.relative_to(root))
            content = p.read_bytes()
            hashes[name] = hashlib.sha256(content).hexdigest()
            archive.writestr(name, content)
    return {"files": hashes, "sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def loaded_files(root, identity):
    """Check that each imported RoboExact runtime module came from the archived bytes."""
    checked = []
    for module, obj in tuple(sys.modules.items()):
        if module == "__main__" and getattr(obj, "__spec__", None):
            module = obj.__spec__.name
        name = module.replace(".", "/")
        relative = next((p for p in (name + ".py", name + "/__init__.py") if p in identity["files"]), None)
        if relative is None:
            continue
        source = Path(obj.__file__).resolve()
        if source != root / relative or file_sha256(source) != identity["files"][relative]:
            raise RuntimeError(f"Loaded {module} outside the recorded runtime snapshot")
        checked.append(relative)
    return sorted(checked)


def model_compiler_identity():
    """Identify the MJCF compiler actually used to import geometry into PhysX."""
    import mujoco

    version = mujoco.mj_versionString()
    result = {"runtime_version": version, "python_version": mujoco.__version__}
    library = Path(mujoco.__file__).parent / f"libmujoco.so.{version}"
    if library.is_file():
        result["packaged_library_sha256"] = file_sha256(library)
    libraries = mapped_model_compilers()
    if libraries is not None:
        result["mapped_libraries"] = libraries
        result["matches_released_library"] = set(libraries.values()) == {MJCF_SHA256}
    return result


def soft_reset_geometry(task):
    import numpy as np

    state = getattr(task, "_current_state", {})
    found = {}
    for field in ("particles", "fem"):
        for name, record in state.get(field, {}).items():
            val = record.get("position_m") if isinstance(record, dict) else record
            if val is None:
                continue
            x = np.asarray(val, dtype="<f8").reshape(-1, 3)
            if len(x):
                found[name] = dict(
                    source=field,
                    points=len(x),
                    centroid_m=x.mean(axis=0),
                    min_m=x.min(axis=0),
                    max_m=x.max(axis=0),
                    positions_f64_le_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                )
    return found


def puzzle_controls(source, alias, scene, specified, reference_mode="privileged"):
    """Read the exact bytes we identify with the release's submitted-trajectory loader."""
    official = reference_entry(alias, reference_mode)
    path = specified.resolve() if specified is not None else source / official["path"]
    tests = source / "tasks" / f"roboarc-{alias}-i01-privileged" / "tests"
    binding = json.loads((tests / "runtime_binding.json").read_text())
    tooling = source / "scripts/roboarc/shared/rcb_topogym.py"
    if file_sha256(tooling) != binding["tooling_sha256"]:
        raise ValueError(f"Puzzle action loader differs from the published binding for {alias}")
    cap = re.search(r"^ENV RCB_MAX_STEPS=(\d+)(?:\s|$)", (tests / "Dockerfile").read_text(), re.MULTILINE)
    if cap is None:
        raise ValueError(f"Missing published action limit for {alias}")
    spec = importlib.util.spec_from_file_location("roboarc_submission_reader", tooling)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    reader.MAX_STEPS = int(cap.group(1))
    digest = hashlib.sha256()
    with path.open("rb") as original, tempfile.NamedTemporaryFile(suffix=".npz") as snapshot:
        for chunk in iter(lambda: original.read(1024 * 1024), b""):
            digest.update(chunk)
            snapshot.write(chunk)
        snapshot.flush()
        checksum = digest.hexdigest()
        official_input = checksum == official["sha256"]
        if specified is None and not official_input:
            raise ValueError(f"Official reference hash differs for {alias}: {checksum}")
        if specified is not None and not official_input:
            standard = reference_entry(alias, "standard")
            if checksum == standard["sha256"]:
                official = standard
                official_input = True
        actions, _ = reader.load_trajectory(
            snapshot.name, scene["task"], scene["action_dim"], layout=scene["action_layout"]
        )
    if official_input and list(actions.shape) != official["shape"]:
        raise ValueError(f"Official action shape differs for {alias}")
    return actions, path, checksum, "official_reference" if official_input else "specified_trajectory"


def execute(args, checkout=None):
    import numpy as np

    root = Path(__file__).resolve().parents[2]
    source = args.roboarc.resolve()
    studio = args.instances.resolve().parent / "studio"
    if studio.is_dir():
        os.environ.setdefault("TOPOGYM_VISUAL_ASSET_ROOT", str(studio))
    if args.task.startswith("ikea-"):
        scene_root = args.scenes or args.instances.resolve().parent / "ikea/scenes"
        cmd = [
            sys.executable,
            "-m",
            "task.RoboDojo.roboarc_lite.ikea.replay",
            "--task",
            args.task,
            "--roboarc",
            str(source),
            "--scenes",
            str(scene_root.resolve()),
            "--instances",
            str(args.instances.resolve()),
            "--out",
            str(args.out.resolve()),
        ]
        if args.trajectory is not None:
            cmd += ["--trajectory", str(args.trajectory.resolve())]
        if args.max_steps:
            cmd += ["--max-rows", str(args.max_steps)]
        if args.no_video:
            cmd += ["--no-record"]
        if args.contact_wrenches:
            cmd += ["--contact-wrenches"]
        if args.ikea_sampled_usd:
            cmd += ["--ikea-sampled-usd"]
        # The child archives its complete runtime and validates the bytes it
        # actually imported. Preserve that process's source and module receipt.
        return subprocess.run(cmd, cwd=root, check=False).returncode

    instance = args.instances.resolve() / (args.task + "-i01")
    pins = json.loads((source / "scripts/roboarc/assets.json").read_text())
    expected_files = puzzle_files(pins, instance.name)
    bound_digest = pins["instances"][instance.name]["instance_sha256"]
    data = verify_puzzle(instance, instance.name, expected_files, bound_digest)
    actions, archive, input_sha, input_source = puzzle_controls(source, args.task, data, args.trajectory, args.reference_mode)
    official_input = input_source == "official_reference"
    control_hz = float(data["control_hz"])
    stride = reference_stride(control_hz, len(actions))
    cap = min(args.max_steps or len(actions), len(actions))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    launch = {
        "task": args.task,
        "mode": "privileged",
        "seed": data["seed"],
        "backend": "Isaac Sim / PhysX",
        "source": input_source,
        "input_trajectory": str(archive),
        "input_sha256": input_sha,
        "requested_rows": cap,
        "control_hz": control_hz,
        "capture_stride": stride,
        "instance_file_sha256": file_sha256(instance / "instance.json"),
        "release_instance_sha256": bound_digest,
        "verified_scene_files": len(expected_files),
        "isaacsim": importlib.metadata.version("isaacsim"),
        "roboarc_commit": subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip(),
        "roboexact_commit": subprocess.check_output(
            ["git", "-C", checkout or root, "rev-parse", "HEAD"], text=True
        ).strip(),
        "runtime_source": "isolated_snapshot" if checkout is not None else "caller",
    }
    if official_input:
        mode = args.reference_mode
        if args.trajectory is not None and input_sha != reference_entry(args.task)["sha256"]:
            mode = "standard"
        launch["reference"] = reference_entry(args.task, mode)
        launch["reference_mode"] = mode
    identity = code_identity(root, out)
    dump(out / "code_identity.json", identity)
    started = time.monotonic()
    device = int(os.environ.get("ROBOARC_ISAAC_GPU", 0))
    physics_device = int(os.environ.get("ROBOARC_PHYSICS_GPU", device))
    kit_threads = int(os.environ.get("ROBOARC_KIT_THREADS", 3))
    if kit_threads < 1:
        raise ValueError("ROBOARC_KIT_THREADS must be positive")
    launch["kit_worker_threads"] = kit_threads
    launch["physics_threads"] = 1
    dump(out / "launch.json", launch)
    extra_args = ["--/physics/numThreads=1", "--/renderer/multiGpu/enabled=false"]
    if directory := os.environ.get("ROBOARC_SHADER_CACHE"):
        shader_cache = Path(directory).resolve()
        shader_cache.mkdir(parents=True, exist_ok=True)
        extra_args.append(f"--/rtx/shaderDb/driverShaderCachePath={shader_cache}")
    from task.RoboDojo.tasks.roboarc_lite import roboarc_lite
    try:
        roboarc_lite.prepare_runtime(instance, source)
    except (OSError, ValueError, RuntimeError):
        (out / "error.txt").write_text(traceback.format_exc())
        raise
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "active_gpu": device,
            "physics_gpu": physics_device,
            "headless": True,
            "disable_viewport_updates": True,
            "create_new_stage": False,
            "multi_gpu": False,
            "renderer": "RayTracedLighting",
            "limit_cpu_threads": kit_threads,
            "extra_args": extra_args,
        }
    )
    task = recorder = None
    failed = False
    try:
        from task.RoboDojo.task_registry import load_task_class

        task = load_task_class("roboarc_lite")[1](instance, source, app)
        task.reset()
        identity["model_compiler"] = model_compiler_identity()
        from scripts.roboarc_lite.cloth_runtime import loaded_cloth_runtime
        cloth_runtime = loaded_cloth_runtime(instance, source, task)
        if cloth_runtime is not None:
            identity["cloth_runtime"] = cloth_runtime
        dump(out / "code_identity.json", identity)
        description = dict(task.describe())
        if args.task == "buzz-wire-3d-02" and (not args.no_video or (instance / "source_visuals").is_dir()):
            from src.buzz_wire_capture.visual_assets import bind_visual_assets

            description["visuals"] = bind_visual_assets(task, instance / "source_visuals", explicit=True)
        description["reset_soft_geometry"] = soft_reset_geometry(task)
        if not args.no_video and args.task != "buzz-wire-3d-02":
            from task.RoboDojo.roboarc_lite.visuals import bind

            description["visuals"] = bind(task, instance, out / "textures")
        dump(out / "scene.json", description)
        if not args.no_video:
            from scripts.roboarc_lite.media.capture import PhysXRecorder

            recorder = PhysXRecorder(task, out, fps=12)
        obs = task.observe()
        from task.RoboDojo.roboarc_lite.core.contact_wrenches import ContactWrenchStream

        contacts = (
            ContactWrenchStream(task, out / "contact_wrenches.jsonl.gz") if args.contact_wrenches else nullcontext()
        )
        with contacts, gzip.open(out / "states.jsonl.gz", "wt", compresslevel=1) as states:
            for i in range(cap + 1):
                if i:
                    obs = task.step(actions[i - 1])
                if obs["step"] != i:
                    raise RuntimeError(f"Unexpected control clock {obs['step']} on row {i}")
                row = {
                    k: obs[k]
                    for k in (
                        "step",
                        "sim_time",
                        "physics_step",
                        "status",
                        "grade",
                        "failure",
                        "joint_positions",
                        "joint_velocities",
                        "joint_efforts",
                        "projected_joint_reactions",
                        "finger_motor_efforts",
                        "tcp_pose_wxyz",
                        "narrow_mechanism",
                        "cloth_coupling",
                        "finger_rail_efforts_n",
                        "rope_tension",
                        "grasp_active",
                        "active_grasp_welds",
                        "body_twists_world",
                        "body_poses_wxyz",
                        "wand_pose_wxyz",
                        "wand_velocity",
                        "wand_com_velocity_world_m_s",
                    )
                    if k in obs
                }
                if "projected_joint_reactions" in row:
                    row["joint_effort_kind"] = obs["joint_effort_kind"]
                if i:
                    row["requested_controls"] = actions[i - 1].tolist()
                    operator = getattr(task, "operator", None)
                    if operator is not None:
                        row["applied_controls"] = np.asarray(operator._targets).tolist()
                    elif args.task == "buzz-wire-3d-02":
                        row["applied_controls"] = np.asarray(task.action).tolist()
                terminal = obs["status"] != "running"
                if terminal or i == cap or i % stride == 0:
                    row["metrics"] = obs["metrics"]
                    if recorder:
                        recorder.capture(obs)
                states.write(json.dumps(row, default=jsonable, separators=(",", ":"), allow_nan=False) + "\n")
                if terminal or i == cap:
                    break
            exhausted = "reference_exhausted" if official_input else "trajectory_exhausted"
            end = obs["status"] if terminal else ("prefix_limit" if cap < len(actions) else exhausted)
        if recorder:
            recorder.close()
            recorder = None
        identity["upstream_source"] = source_identity(source, args.task)
        if checkout is not None:
            identity["loaded_files"] = loaded_files(root, identity)
        dump(out / "code_identity.json", identity)
        result = dict(
            task=args.task,
            backend=launch["backend"],
            source=input_source,
            input_sha256=input_sha,
            input_rows=len(actions),
            executed_rows=i,
            complete_input_or_terminal=(terminal or i == len(actions)),
            status=obs["status"],
            grade=obs["grade"],
            failure=obs["failure"],
            infra_error=obs["status"] == "simulator_instability",
            termination=end,
            sim_time_s=obs["sim_time"],
            metrics=obs["metrics"],
            wall_time_s=time.monotonic() - started,
        )
        if official_input:
            result.update(reference_sha256=input_sha, reference_mode=launch["reference_mode"],
                          complete_reference_or_terminal=result["complete_input_or_terminal"])
        save_result(out, result)
    except BaseException:
        failed = True
        (out / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        if recorder:
            recorder.close()
        if task:
            task.close()
        app.close(exit_code=int(failed))
    return int(failed)


def main():
    args = options()
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="roboarc-lite-runtime-") as temp:
        scratch = Path(temp)
        code_identity(root, scratch)
        stage = scratch / "checkout"
        with zipfile.ZipFile(scratch / "source_snapshot.zip") as archive:
            archive.extractall(stage)
        params = [
            "--task",
            args.task,
            "--roboarc",
            str(args.roboarc.resolve()),
            "--instances",
            str(args.instances.resolve()),
            "--out",
            str(args.out.resolve()),
        ]
        if args.scenes:
            params += ["--scenes", str(args.scenes.resolve())]
        if args.trajectory is not None:
            params += ["--trajectory", str(args.trajectory.resolve())]
        else:
            params += ["--reference-mode", args.reference_mode]
        if args.max_steps:
            params += ["--max-steps", str(args.max_steps)]
        if args.no_video:
            params += ["--no-video"]
        if args.contact_wrenches:
            params += ["--contact-wrenches"]
        if args.ikea_sampled_usd:
            params += ["--ikea-sampled-usd"]
        env = os.environ.copy()
        for variable in ("ROBOARC_SHADER_CACHE", "TOPOGYM_VISUAL_ASSET_ROOT", "TOPOGYM_ASSET_ROOT"):
            if env.get(variable):
                env[variable] = str(Path(env[variable]).resolve())
        paths = [str(Path(p).resolve()) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        env["PYTHONPATH"] = os.pathsep.join([str(stage), *paths])
        start = (
            "import pathlib,sys; from scripts.roboarc_lite.replay import execute,options;"
            "checkout=pathlib.Path(sys.argv.pop(1)); raise SystemExit(execute(options(),checkout))"
        )
        return subprocess.run(
            [sys.executable, "-u", "-c", start, str(root), *params], cwd=stage, env=env, check=False
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
