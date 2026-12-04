"""Compile fixed-gain scalar MJCF transmissions into native drives or measured force control."""

import mujoco
import numpy as np


class ScalarMotors:
    def __init__(self, model, *, explicit_position_hinges=False):
        self.model = m = model
        self.servos = np.full(m.njnt, -1, dtype=int)
        self.explicit = {}
        self.joints = set()
        self.stiffness = m.jnt_stiffness.copy()
        self.damping = m.dof_damping[m.jnt_dofadr].copy()
        self.max_force = np.full(m.njnt, np.inf)
        clamp_disabled = bool(int(m.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL))
        self.clip_control = m.actuator_ctrllimited.astype(bool) & (not clamp_disabled)
        groups = {}
        for i in np.flatnonzero(m.actuator_trntype == int(mujoco.mjtTrn.mjTRN_JOINT)):
            j = int(m.actuator_trnid[i, 0])
            if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                groups.setdefault(j, []).append(int(i))
        for j, actuators in groups.items():
            self.joints.add(j)
            self.damping[j] = 0.0  # passive viscosity acts outside motor limits via native joint friction
            for i in actuators:
                if (
                    m.actuator_dyntype[i] != int(mujoco.mjtDyn.mjDYN_NONE)
                    or m.actuator_gaintype[i] != int(mujoco.mjtGain.mjGAIN_FIXED)
                    or int(m.actuator_biastype[i])
                    not in (int(mujoco.mjtBias.mjBIAS_NONE), int(mujoco.mjtBias.mjBIAS_AFFINE))
                ):
                    raise ValueError(f"Unsupported nonlinear scalar transmission {m.actuator(i).name}")
            i = actuators[0]
            gear = m.actuator_gear[i, 0]
            limits = [-np.inf, np.inf]
            if m.actuator_forcelimited[i]:
                limits = sorted(m.actuator_forcerange[i] * gear)
            if m.jnt_actfrclimited[j]:
                limits = [max(limits[0], m.jnt_actfrcrange[j, 0]), min(limits[1], m.jnt_actfrcrange[j, 1])]
            kp, kv = -m.actuator_biasprm[i, 1:3] * gear**2
            affine = m.actuator_biastype[i] == int(mujoco.mjtBias.mjBIAS_AFFINE)
            if (
                affine
                and len(actuators) == 1
                and m.jnt_stiffness[j] == 0
                and kp > 0
                and kv >= 0
                # The explicit path samples a pure position motor at the start of the step.
                and not (explicit_position_hinges and kv == 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE)
                and limits[0] == -limits[1]
            ):
                self.servos[j] = i
                self.stiffness[j], self.damping[j], self.max_force[j] = kp, kv, limits[1]
            else:
                # A single symmetric drive cap cannot encode multiple motors, an
                # asymmetric interval or an uncapped parallel spring. Leave that
                # spring on the PhysX drive and send the clipped motor effort directly.
                self.explicit[j] = np.array(actuators)

    def controls(self, action):
        out = action.copy()
        take = self.clip_control
        out[take] = np.clip(out[take], self.model.actuator_ctrlrange[take, 0], self.model.actuator_ctrlrange[take, 1])
        return out

    def targets(self, controls, actuators):
        m = self.model
        bias = m.actuator_biasprm[actuators]
        gear = m.actuator_gear[actuators, 0]
        return (m.actuator_gainprm[actuators, 0] * controls[actuators] + bias[:, 0]) / (-bias[:, 1] * gear)

    def apply_explicit(self, env):
        m = self.model
        buffers = {}
        for j, ids in self.explicit.items():
            view, slot = env._joint_view[j]
            if view not in buffers:
                buffers[view] = (
                    view.get_dof_positions()[0],
                    view.get_dof_velocities()[0],
                    view.get_dof_actuation_forces().copy(),
                )
            positions, speeds, efforts = buffers[view]
            gear = m.actuator_gear[ids, 0]
            position = positions[slot] + m.qpos0[m.jnt_qposadr[j]]
            forces = m.actuator_gainprm[ids, 0] * env._motor_controls[ids]
            bias = m.actuator_biasprm[ids]
            affine = m.actuator_biastype[ids] == int(mujoco.mjtBias.mjBIAS_AFFINE)
            forces[affine] += (bias[:, 0] + gear * (bias[:, 1] * position + bias[:, 2] * speeds[slot]))[affine]
            limited = m.actuator_forcelimited[ids].astype(bool)
            forces[limited] = np.clip(
                forces[limited], m.actuator_forcerange[ids[limited], 0], m.actuator_forcerange[ids[limited], 1]
            )
            torque = gear @ forces
            efforts[0, slot] = np.clip(torque, *m.jnt_actfrcrange[j]) if m.jnt_actfrclimited[j] else torque

        adapter = getattr(env, "adapter", None)
        for drive in getattr(adapter, "dry_friction", ()):
            if drive.rails is not None and drive.rails.dry_forces is not None:
                buffers[drive.view][2][0, drive.slots] += drive.rails.dry_forces
        for view, (_, _, efforts) in buffers.items():
            view.set_dof_actuation_forces(efforts, env._idx)
