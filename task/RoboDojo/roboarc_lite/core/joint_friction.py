"""Map positive-time-constant MJCF dry-friction rows to limited PhysX velocity drives."""

import mujoco
import numpy as np


def bounded_friction_drives(env):
    """Bind new articulation views after the stage or episode is reset."""
    m = env.model
    if (m.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            or env.sim.get_physics_context().get_solver_type() != "PGS"):
        raise ValueError("Bounded dry friction requires implicitfast source physics and PhysX PGS")
    drives = []
    for _, view, slots, joints, _ in env.arts:
        active = m.dof_frictionloss[m.jnt_dofadr[joints]] > 0
        if active.any():
            drives.append(JointFrictionDrive(env, view, slots[active], joints[active]))
    return drives


class JointFrictionDrive:
    """One force-limited velocity row per dry axis, independent of the position motor."""

    @classmethod
    def passive_axis(cls, env, name):
        model = env.model
        joint = model.joint(name).id
        actuated = (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (model.actuator_trnid[:, 0] == joint)
        dof = model.jnt_dofadr[joint]
        if actuated.any() or model.jnt_stiffness[joint] or model.dof_frictionloss[dof] <= 0:
            raise ValueError(f"Expected an unactuated, spring-free dry-friction axis: {name}")
        view, slot = env._joint_view[joint]
        drive = cls(env, view, np.array([slot]), np.array([joint]), passive=True)
        # Keep viscous loss independent of the force-limited dry row.
        friction = view.get_dof_friction_properties().copy()
        friction[0, slot, 2] = model.dof_damping[dof]
        view.set_dof_friction_properties(friction, env._idx)
        np.testing.assert_allclose(view.get_dof_friction_properties()[0, slot, 2], friction[0, slot, 2])
        return drive

    def __init__(self, env, view, slots, joints, *, passive=False):
        m = env.model
        if (not passive and any(j not in env.author.motors.explicit for j in joints)) or np.any(m.jnt_stiffness[joints]):
            raise ValueError("Dry-friction axes require a separate explicit motor and no parallel joint spring")
        dofs = m.jnt_dofadr[joints]
        d0, dmax = m.dof_solimp[dofs, :2].T
        time_constant = m.dof_solref[dofs, 0]
        if not np.all((d0 > 0) & (d0 < 1) & (dmax > 0) & (time_constant > 0)):
            raise ValueError("Expected a positive time constant and valid zero-residual dry-friction impedance")
        if not int(m.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE):
            time_constant = np.maximum(time_constant, 2 * env.sub_dt)

        self.view, self.slots, self.joints = view, slots, joints
        self.idx, self.h = env._idx, env.sub_dt
        self.names = [m.joint(j).name for j in joints]
        self.exact_diagonal = bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT))
        self.nominal_inverse_mass = m.dof_invweight0[dofs]
        self.impedance_ratio = (1 - d0) / d0
        self.velocity_gain = 2 / (dmax * time_constant)
        self.viscosity = m.dof_damping[dofs]
        self.env = env
        self.joint_damping = np.zeros(view.max_dofs)
        for joint, (owner, slot) in env._joint_view.items():
            if owner is view:
                self.joint_damping[slot] = m.dof_damping[m.jnt_dofadr[joint]]

        velocity_dependent = (
            (m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
            & (m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
            & (m.actuator_biasprm[:, 2] != 0)
        )
        self.velocity_motors = []
        for actuator in np.flatnonzero(velocity_dependent):
            joint = int(m.actuator_trnid[actuator, 0])
            owner, slot = env._joint_view[joint]
            if owner is view:
                self.velocity_motors.append((actuator, joint, slot))

        friction = view.get_dof_friction_properties().copy()
        limits = view.get_dof_max_forces().copy()
        friction[0, slots, :2] = 0  # the bounded drive replaces the static and dynamic Coulomb terms
        limits[0, slots] = m.dof_frictionloss[dofs]
        view.set_dof_friction_properties(friction, self.idx)
        view.set_dof_max_forces(limits, self.idx)
        self.rails = None
        if not passive and env.author.force_rail_equalities:
            from .aloha_rails import AlohaRailResponse

            self.rails = AlohaRailResponse(self)
        self.update()
        if not (np.array_equal(view.get_dof_max_forces()[0, slots], limits[0, slots])
                and np.array_equal(view.get_dof_friction_properties()[0, slots], friction[0, slots])):
            raise RuntimeError("PhysX did not retain the bounded dry-friction row")

    def _implicit_damping(self, velocities):
        # A saturated affine motor has zero local force derivative.
        m = self.env.model
        damping = self.joint_damping.copy()
        positions = self.view.get_dof_positions()[0]
        for actuator, joint, slot in self.velocity_motors:
            gear = m.actuator_gear[actuator, 0]
            bias = m.actuator_biasprm[actuator]
            position = positions[slot] + m.qpos0[m.jnt_qposadr[joint]]
            force = (
                m.actuator_gainprm[actuator, 0] * self.env._motor_controls[actuator] + bias[0]
                + gear * (bias[1] * position + bias[2] * velocities[slot])
            )
            low, high = m.actuator_forcerange[actuator]
            if not m.actuator_forcelimited[actuator] or low < force < high:
                damping[slot] -= gear**2 * bias[2]
        return damping

    def update(self):
        view, slots = self.view, self.slots
        velocities = view.get_dof_velocities()[0]
        inverse_mass = self.nominal_inverse_mass
        passive_factor = 1 + self.h * self.viscosity * inverse_mass
        if self.exact_diagonal:
            # PhysX returns the rigid link mass matrix and rotor armatures separately.
            mass = view.get_generalized_mass_matrices()[0].astype(float)
            armature = view.get_dof_armatures()[0]
            offset = len(mass) - len(armature)
            columns = np.arange(offset, len(mass))
            mass[columns, columns] += armature
            mobility = np.linalg.inv(mass)
            inverse_mass = mobility.diagonal()[slots + offset]
            # The source implicitfast response includes damping on the entire articulation.
            mass[columns, columns] += self.h * self._implicit_damping(velocities)
            implicit_mobility = np.linalg.inv(mass)
            implicit_inverse_mass = implicit_mobility.diagonal()[slots + offset]
            passive_factor = inverse_mass / implicit_inverse_mass

        # At zero residual R=W*(1-d0)/d0. With implicit passive viscosity,
        # the source scalar row gives D=p/(h*R) and target v=(1-h*B/p)*v_start.
        # SDK coupling and capping of simultaneous rows remain in its PGS solve.
        self.multiplier = 1 - self.h * self.velocity_gain / passive_factor
        self.inverse_mass = inverse_mass
        dampings = view.get_dof_dampings().copy()
        target = view.get_dof_velocity_targets().copy()
        dampings[0, slots] = passive_factor / (self.h * inverse_mass * self.impedance_ratio)
        target[0, slots] = velocities[slots] * self.multiplier
        view.set_dof_dampings(dampings, self.idx)
        if self.rails is not None:
            self.input_velocity = velocities[slots].copy()
            self.correction = self.rails.target_correction(velocities, mobility, implicit_mobility, passive_factor)
            target[0, slots] += self.correction
        view.set_dof_velocity_targets(target, self.idx)

    def readback(self):
        view, slots = self.view, self.slots
        damping = view.get_dof_dampings()[0, slots]
        limits = view.get_dof_max_forces()[0, slots]
        friction = view.get_dof_friction_properties()[0, slots]
        target = view.get_dof_velocity_targets()[0, slots]
        rows = {
            name: {
                "sdk_drive_damping_nms_per_rad": float(damping[k]),
                "sdk_force_limit_nm": float(limits[k]),
                "sdk_friction_static_dynamic_viscous": friction[k].tolist(),
                "sdk_target_velocity_rad_s": float(target[k]),
                "source_diagexact": self.exact_diagonal,
                "inverse_joint_inertia": float(self.inverse_mass[k]),
                "target_velocity_over_measured_velocity": float(self.multiplier[k]),
            }
            for k, name in enumerate(self.names)
        }
        if self.rails is not None:
            for k, name in enumerate(self.names):
                speed = self.input_velocity[k]
                rows[name].update(
                    uncoupled_velocity_multiplier=float(self.multiplier[k]),
                    coupled_target_velocity_correction_rad_s=float(self.correction[k]),
                    target_velocity_over_measured_velocity=float(target[k] / speed) if speed else None,
                )
        return rows
