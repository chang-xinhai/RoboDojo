"""Apply the released ALOHA dry-joint limits with the model's active diagonal solver flag."""

import mujoco
import numpy as np

from ..core.joint_friction import JointFrictionDrive


class ArmDryRows:
    def __init__(self, env):
        model = env.model
        if model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
            raise ValueError("Clock dry friction requires the source implicitfast integrator")
        if env.sim.get_physics_context().get_solver_type() != "PGS":
            raise ValueError("Clock dry friction requires the PhysX PGS solver")
        actuated = set(map(int, model.actuator_trnid[:, 0]))
        self.groups = []
        for _, view, slots, joints, _ in env.arts:
            active = np.array(
                [int(joint) in actuated and model.dof_frictionloss[model.jnt_dofadr[joint]] > 0 for joint in joints]
            )
            if active.any():
                self.groups.append(JointFrictionDrive(env, view, slots[active], joints[active]))
        names = {name for group in self.groups for name in group.names}
        expected = {f"{arm}/{joint}" for arm in ("left", "right") for joint in ("shoulder", "elbow")}
        if names != expected:
            raise ValueError(f"Unexpected Clock dry-friction hinges: {sorted(names)}")

    def update_targets(self):
        for group in self.groups:
            group.update()

    def readback(self):
        return {"solver": "PGS", "joints": {k: v for group in self.groups for k, v in group.readback().items()}}


class ClockArm:
    explicit_position_hinges = True

    def author(self, env):
        env.sim.get_physics_context().set_solver_type("PGS")

    def initialize(self, env):
        self.friction = ArmDryRows(env)

    def before_substep(self, env):
        self.friction.update_targets()

    def describe(self, env, description):
        description["clock_arm_dry_joints"] = self.friction.readback()
        return description
