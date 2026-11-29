"""Check a live puzzle's public effort against the measured state entering its last solver step."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from scripts.roboarc_lite.catalog import reference_for


def sample(task, reference):
    model = task.model
    reference.qpos[:] = task.data.qpos
    reference.qvel[:] = task.data.qvel
    reference.ctrl[:] = task.data.ctrl
    # Read scalar DOFs directly from the SDK. They include the finger joints
    # used by the Panda's coupled transmission and the ALOHA gripper.
    for _, view, slots, joints, _ in task.arts:
        if len(joints):
            pos = model.jnt_qposadr[joints]
            reference.qpos[pos] = view.get_dof_positions()[0, slots] + model.qpos0[pos]
            reference.qvel[model.jnt_dofadr[joints]] = view.get_dof_velocities()[0, slots]
    mujoco.mj_forward(model, reference)
    robot = task.operator.robot
    forces = reference.qfrc_actuator[robot.entity._dadr]
    result = np.zeros(robot.action_dim)
    for name, group in robot.groups.items():
        result[robot.arm_slice[name]] = [forces[robot.joint[j].dofs_idx_local[0]] for j in group.arm_joints]
        result[robot.grip_index[name]] = sum(forces[robot.joint[j].dofs_idx_local[0]] for j in group.actuated_fingers)
    return result


def check(app, source, instances, name):
    from task.RoboDojo.tasks.roboarc_lite import roboarc_lite

    task = roboarc_lite(instances / (name + "-i01"), source, app)
    try:
        actuators = mujoco.MjData(task.model)
        observed = task.reset()
        np.testing.assert_allclose(observed["joint_efforts"], sample(task, actuators), atol=1e-8, rtol=0)
        with np.load(reference_for(name, source)[0]) as data:
            commands = data["actions"][:80]
        original_step = task.sim.step
        pre = None
        observed_steps = 0

        def measure_before_integration(*args, **kwargs):
            nonlocal pre, observed_steps
            if (task.substep + 1) % task.substeps == 0:
                pre = sample(task, actuators)
                observed_steps += 1
            return original_step(*args, **kwargs)

        task.sim.step = measure_before_integration
        try:
            largest_post_difference = 0.0
            largest_pre_difference = 0.0
            for command in commands:
                pre = None
                row = task.step(command)
                if pre is None:
                    raise AssertionError("Missing final solver step")
                public = np.asarray(row["joint_efforts"])
                largest_pre_difference = max(largest_pre_difference, float(np.max(abs(public - pre))))
                largest_post_difference = max(
                    largest_post_difference, float(np.max(abs(public - sample(task, actuators))))
                )
            if largest_pre_difference > 1e-8 or largest_post_difference < 1e-6:
                raise AssertionError((name, largest_pre_difference, largest_post_difference))
            return dict(
                task=name,
                rows=len(commands),
                measured_ticks=observed_steps,
                max_pre_step_error=largest_pre_difference,
                max_difference_from_post_step=largest_post_difference,
            )

        finally:
            task.sim.step = original_step
    finally:
        task.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roboarc", required=True, type=Path)
    parser.add_argument("--instances", required=True, type=Path)
    parser.add_argument(
        "--task",
        choices=("interlocked-claws-08", "clock-assembling-01", "fiber-bundling-09"),
        default="interlocked-claws-08",
    )
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            create_new_stage=False,
            disable_viewport_updates=True,
            multi_gpu=False,
            limit_cpu_threads=6,
            extra_args=["--/physics/numThreads=1"],
        )
    )
    try:
        print(json.dumps(check(app, args.roboarc.resolve(), args.instances.resolve(), args.task)), flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
