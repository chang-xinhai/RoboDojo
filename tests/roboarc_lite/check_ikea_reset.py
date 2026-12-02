"""Verify repeated home resets after ordinary contact and a live external load."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from stage_pose import check_stage_pose


def read_state(task):
    fields = {}
    for name in ("qpos", "qvel", "ctrl", "eq_active", "xfrc_applied", *task.data._body_fields):
        field = np.ascontiguousarray(getattr(task.data, name))
        fields[name] = hashlib.sha256(field.view(np.uint8)).digest()
    # Contact callback ordering is internal to PhysX. Compare each measured
    # force and contact location together with its two source geometry IDs.
    readings = sorted(json.dumps(row, sort_keys=True) for row in task.engine.contacts)
    fields["contacts"] = hashlib.sha256("\n".join(readings).encode()).digest()
    fields["clock"] = (task.physics_steps, float(task.data.time))
    fields["events"] = tuple(tuple(sorted(event.items())) for event in task.weld_events)
    fields["warnings"] = tuple((int(w.number), int(w.lastinfo)) for w in task.data.raw.warning)
    return fields


def run(app, task_class, name, scenes, roboarc):
    task = task_class(scenes / name, roboarc, app)
    actions = task.release.read_actions()[:192]

    def episode():
        check_stage_pose(task.engine)
        yield read_state(task)
        with task.sampled_usd(True):
            for command in actions[:160]:
                task.step(command)
                yield read_state(task)

    try:
        from cooked_mesh import check_cooked_mesh

        if name == "ikea365":
            check_cooked_mesh(task.engine, "same_screw_thr_core", task.release.home["qpos"])
        elif name == "stegesund":
            for geom_name in ("half_A/g028", "half_B/g028"):
                geom = task.model.geom(geom_name).id
                if len(task.engine.author.collider_paths(geom)) != 4:
                    raise AssertionError(f"{geom_name} needs four registered longitudinal cells")
                check_cooked_mesh(task.engine, geom_name, task.release.home["qpos"])
        fresh = list(episode())
        if not task.engine.contacts:
            raise AssertionError("The released trajectory prefix never exercised the expected support contact")
        for loaded in (False, True):
            if loaded:
                free_joint = int(np.flatnonzero(task.model.jnt_type == 0)[0])
                body = int(task.model.jnt_bodyid[free_joint])
                task.data.raw.xfrc_applied[body, 2] = 2.0
                task.step()
            task.reset()
            for i, (a, b) in enumerate(zip(fresh, episode(), strict=True)):
                different = [key for key in a if a[key] != b[key]]
                if different:
                    raise AssertionError(f"{name} reset after external load={loaded}, row {i}, fields {different}")
        checkpoint = task.get_state()
        expected = None
        for _ in range(3):
            task.set_state(checkpoint)
            check_stage_pose(task.engine)
            states = [read_state(task)]
            with task.sampled_usd(True):
                for command in actions[160:]:
                    task.step(command)
                    states.append(read_state(task))
            if expected is not None and states != expected:
                raise AssertionError(f"{name} produced different states after restoring the same checkpoint")
            expected = states
        # The published validity rule reacts to a warning raised since its
        # baseline. An event in a later branch must disappear on restoration.
        clean = task.get_state()
        warning_index = task.validity._warn_idx[0]
        warning = task.data.raw.warning[warning_index]
        warning.number += 1
        warning.lastinfo = 17
        task.step(actions[-1])
        if task.validity.breakdown is None or task.validity.breakdown["kind"] != "warning":
            raise AssertionError(f"{name} missed a new warning")
        warned = task.get_state()
        task.set_state(clean)
        task.step(actions[-1])
        if task.validity.breakdown is not None:
            raise AssertionError(f"{name} retained a warning from a discarded branch")
        task.set_state(warned)
        if read_state(task)["warnings"] != tuple(warned["warnings"]):
            raise AssertionError(f"{name} lost the warning counter or its lastinfo")
        task.reset()
        if read_state(task) != fresh[0]:
            raise AssertionError(f"{name} retained a warning after returning home")
        print(f"{name} matched {len(fresh)} home observations and {len(expected)} repeated checkpoint observations.")
    finally:
        task.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("kyrre", "stegesund", "svallet", "ikea365"), required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--roboarc", type=Path, required=True)
    args = parser.parse_args()
    scenes = args.scenes.resolve()
    from task.RoboDojo.task_registry import load_task_class

    _, task_class = load_task_class("roboarc_lite")
    task_class.prepare_runtime(scenes / args.task, args.roboarc)
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            create_new_stage=False,
            disable_viewport_updates=True,
            multi_gpu=False,
            limit_cpu_threads=3,
            extra_args=["--/physics/numThreads=1"],
        )
    )
    try:
        run(app, task_class, args.task, scenes, args.roboarc.resolve())
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
