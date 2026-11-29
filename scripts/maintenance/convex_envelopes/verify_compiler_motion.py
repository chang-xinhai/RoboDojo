"""Capture and compare real PhysX motion through the registered puzzle API with two MuJoCo compilers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(args):
    if args.controls < 1:
        raise ValueError("At least one official control is required")
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = args.runtime.resolve()
    sys.path.insert(0, str(runtime))
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            disable_viewport_updates=True,
            multi_gpu=False,
            create_new_stage=False,
            active_gpu=int(os.getenv("ROBOARC_ISAAC_GPU", "0")),
            physics_gpu=0,
            limit_cpu_threads=3,
            extra_args=["--/physics/numThreads=1"],
        )
    )
    try:
        import mujoco

        from task.RoboDojo.roboarc_lite.core import mesh_frames
        from task.RoboDojo.task_registry import load_task_class

        original = mesh_frames.collision_frame
        registrations = []

        def measure_registration(vertices, quat):
            result = original(vertices, quat)
            if result[1] is not None:
                registrations.append(len(vertices))
            return result

        mesh_frames.collision_frame = measure_registration
        instance = args.instances.resolve() / (args.task + "-i01")
        try:
            task = load_task_class("roboarc_lite")[1](instance, args.roboarc.resolve(), app)
        finally:
            mesh_frames.collision_frame = original
        task.reset()
        m = task.model
        # Include the moving owner of each welded group once. Read actual SDK poses,
        # independent of the compiler-specific inertial frame or collision mesh axes.
        owners = sorted({int(i) for i in task.author.owner if i > 0 and m.body_weldid[i] != 0})
        paths = [task.author.paths[i] for i in owners]
        view = task.simview.create_rigid_body_view(paths)
        order = np.asarray([view.prim_paths.index(path) for path in paths], dtype=int)
        names = [m.body(i).name for i in owners]
        sources = list(task.arts)
        joints = [m.joint(int(j)).name for _, _, _, jj, _ in sources for j in jj]
        poses, positions = [], []

        def sample():
            poses.append(view.get_transforms()[order].copy())
            positions.append(np.concatenate([v.get_dof_positions()[0, indices] for _, v, indices, _, _ in sources]))

        sample()
        step = task.sim.step

        def measure_step(*p, **kw):
            result = step(*p, **kw)
            sample()
            return result

        task.sim.step = measure_step
        trajectory = args.roboarc.resolve() / "scripts/roboarc/oracles" / instance.name / "privileged.npz"
        with np.load(trajectory) as data:
            actions = data["actions"][: args.controls].copy()
        if len(actions) != args.controls:
            raise ValueError("Requested more controls than the released trajectory contains")
        controls, flags, ticks = [], [], []
        for row in actions:
            result = task.step(row)
            controls.append(np.asarray(task.operator._targets).copy())
            flags.append([result["status"], bool(result["grade"]), bool(result["grasp_active"])])
            ticks.append(len(poses) - 1)
        task.sim.step = step
        np.savez_compressed(
            args.output / "motion.npz",
            poses_xyzw=poses,
            dof_positions=positions,
            applied_controls=controls,
            source_actions=actions,
            control_end_substeps=ticks,
        )
        cmp = mujoco.mj_versionString()
        if cmp != args.compiler:
            raise ValueError(f"Expected {args.compiler}, got {cmp}")
        library = next(Path(mujoco.__file__).parent.glob("libmujoco.so*"))
        loaded = Path(sys.modules[type(task).__module__].__file__).resolve().relative_to(runtime)
        meta = dict(
            task=args.task,
            compiler=cmp,
            compiler_library_sha256=digest(library),
            runtime_tree=runtime.name,
            loaded_task=str(loaded),
            loaded_task_sha256=digest(runtime / loaded),
            task_registry="roboarc_lite",
            asset_instance_sha256=digest(instance / "instance.json"),
            reference_sha256=digest(trajectory),
            controls=len(actions),
            substeps=len(poses) - 1,
            substep_dt_s=task.sub_dt,
            body_names=names,
            joints=joints,
            checks=flags,
            actual_nonidentity_mesh_registrations=len(registrations),
        )
        (args.output / "receipt.json").write_text(json.dumps(meta, indent=2) + "\n")
        task.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
    else:
        app.close()


def compare(args):
    inputs = [json.loads((p / "receipt.json").read_text()) for p in (args.qualified, args.candidate)]
    first, second = inputs
    if args.position_mm < 0 or args.angle_deg < 0:
        raise ValueError("Motion tolerances must be nonnegative")
    for key in (
        "task",
        "runtime_tree",
        "body_names",
        "loaded_task_sha256",
        "joints",
        "reference_sha256",
        "asset_instance_sha256",
        "controls",
        "substeps",
        "substep_dt_s",
    ):
        if first[key] != second[key]:
            raise ValueError(f"Unmatched runs for {key}")
    if any(len(row["checks"]) != row["controls"] for row in inputs):
        raise ValueError("Missing public control-boundary checks")
    if first["compiler_library_sha256"] == second["compiler_library_sha256"]:
        raise ValueError("Both runs reported the same native compiler library")
    if (first["compiler"], second["compiler"]) != ("3.12.0", "3.14.0"):
        raise ValueError("The two actual compiler versions must be 3.12.0 and 3.14.0")
    if first["actual_nonidentity_mesh_registrations"] or not second["actual_nonidentity_mesh_registrations"]:
        raise ValueError("The test did not exercise both compiler paths")
    a = np.load(args.qualified / "motion.npz")
    b = np.load(args.candidate / "motion.npz")
    for key in ("source_actions", "control_end_substeps"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Unmatched physical clocks or official actions ({key})")
    x, y = a["poses_xyzw"].astype(float), b["poses_xyzw"].astype(float)
    expected_shape = (first["substeps"] + 1, len(first["body_names"]), 7)
    if x.shape != expected_shape or y.shape != expected_shape:
        raise ValueError("Missing physical substep or named rigid body")
    positions = np.linalg.norm(x[:, :, :3] - y[:, :, :3], axis=2) * 1000
    q, r = x[:, :, 3:], y[:, :, 3:]
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    r /= np.linalg.norm(r, axis=2, keepdims=True)
    chord = np.minimum(np.linalg.norm(q - r, axis=2), np.linalg.norm(q + r, axis=2))
    angle = np.rad2deg(4 * np.arcsin(np.clip(chord / 2, 0, 1)))
    names = first["body_names"]
    arm = np.asarray([name.startswith(("left/", "right/")) for name in names])
    if not arm.any() or arm.all():
        raise ValueError("This regression expects both registered ALOHA links and moving task bodies")

    def peak(arr, select):
        subset = arr[:, select]
        tick, k = np.unravel_index(np.argmax(subset), subset.shape)
        return dict(
            value=float(subset[tick, k]),
            substep=int(tick),
            name=np.asarray(names)[select][k].item(),
        )

    metrics = {
        k: dict(position_mm=peak(positions, select), orientation_deg=peak(angle, select))
        for k, select in (("robot", arm), ("objects", ~arm))
    }
    flags = [i for i, (u, v) in enumerate(zip(first["checks"], second["checks"]), 1) if u != v]
    finite = all(
        np.isfinite(v).all()
        for v in (
            positions,
            angle,
            a["dof_positions"],
            b["dof_positions"],
            a["applied_controls"],
            b["applied_controls"],
        )
    )
    ok = (
        finite
        and not flags
        and np.array_equal(a["applied_controls"], b["applied_controls"])
        and all(
            v["position_mm"]["value"] <= args.position_mm and v["orientation_deg"]["value"] <= args.angle_deg
            for v in metrics.values()
        )
    )
    travel = np.linalg.norm(x[:, :, :3] - x[0, :, :3], axis=2) * 1000
    observed_motion = {
        name: float(np.max(travel[:, selection])) for name, selection in (("robot", arm), ("objects", ~arm))
    }
    if not all(value > 0 for value in observed_motion.values()):
        raise ValueError("The release prefix must move at least one actual object and one robot link")
    if np.any(np.diff(np.r_[0, a["control_end_substeps"]]) <= 0):
        raise ValueError("Each requested control must advance the physical solver")
    result = dict(
        pass_with_preregistered_tolerances=ok,
        byte_equal_arrays={key: bool(np.array_equal(a[key], b[key])) for key in a},
        maximum_travel_from_reset_mm=observed_motion,
        limits=dict(world_position_mm=args.position_mm, world_angle_deg=args.angle_deg),
        task=first["task"],
        controls=first["controls"],
        solver_substeps=first["substeps"],
        physics_dt_s=first["substep_dt_s"],
        compiler_library_sha256=[i["compiler_library_sha256"] for i in inputs],
        actual_mesh_registrations=[i["actual_nonidentity_mesh_registrations"] for i in inputs],
        world_motion=metrics,
        terminal_grasp_or_grade_disagreements=flags,
        max_public_applied_control_difference=float(np.max(abs(a["applied_controls"] - b["applied_controls"]))),
        max_dof_coordinate_difference=float(np.max(abs(a["dof_positions"] - b["dof_positions"]))),
        actual_robot_bodies=int(arm.sum()),
        actual_task_bodies=int((~arm).sum()),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not ok:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    run = modes.add_parser(
        "capture",
        help="Start an actual Kit run using this interpreter and one prepared compiler",
    )
    for name in ("runtime", "instances", "roboarc", "output"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--compiler", choices=["3.12.0", "3.14.0"], required=True)
    run.add_argument("--task", default="cast-keyhole-05")
    run.add_argument("--controls", type=int, default=120)
    run.set_defaults(func=capture)
    check = modes.add_parser("compare", help="Check every registered physical substep in the two runs")
    for name in ("qualified", "candidate", "output"):
        check.add_argument("--" + name, type=Path, required=True)
    check.add_argument("--position-mm", type=float, default=0.25)
    check.add_argument("--angle-deg", type=float, default=0.25)
    check.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
