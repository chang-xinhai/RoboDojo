"""Recover the released implicit integrator's acceleration from real PhysX joint velocities."""
import mujoco
import numpy as np


class ClothRobotAcceleration:
    """Solver-facing qacc for the scalar ALOHA joints that bound the three released blankets."""

    def __init__(self, model):
        self.model = model
        self.pose = mujoco.MjData(model)
        self.mass = np.empty((model.nv, model.nv))
        self.previous_velocity = np.empty(model.nv)
        self.damping = model.dof_damping.copy()
        self.drives = np.flatnonzero(model.actuator_biasprm[:, 2])
        if not (model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
                and np.all(np.isin(model.jnt_type, [mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE]))
                and np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                and np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
                and np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)):
            raise ValueError("The blanket boundary requires scalar direct joint motors with implicitfast damping")
        self.dofs = model.jnt_dofadr[model.actuator_trnid[self.drives, 0]]
        self.drive_damping = -model.actuator_biasprm[self.drives, 2] * model.actuator_gear[self.drives, 0] ** 2

    def begin(self, data):
        self.pose.qpos[:] = data.qpos
        self.previous_velocity[:] = data.qvel
        self.damping[:] = self.model.dof_damping
        # A force-limited motor at its stop contributes no velocity derivative.
        ranges = self.model.actuator_forcerange[self.drives]
        force = data.actuator_force[self.drives]
        active = ~self.model.actuator_forcelimited[self.drives] | ((force > ranges[:, 0]) & (force < ranges[:, 1]))
        np.add.at(self.damping, self.dofs[active], self.drive_damping[active])

    def finish(self, data, dt):
        # M(q_start) qacc = (M(q_start) + dt D) (v_end - v_start) / dt.
        # Both velocities are measured from the same completed PhysX substep.
        mujoco.mj_kinematics(self.model, self.pose)
        mujoco.mj_comPos(self.model, self.pose)
        mujoco.mj_crb(self.model, self.pose)
        mujoco.mj_fullM(self.model, self.pose, self.mass)
        delta_velocity = data.qvel - self.previous_velocity
        data.qacc[:] = delta_velocity / dt + np.linalg.solve(self.mass, self.damping * delta_velocity)
