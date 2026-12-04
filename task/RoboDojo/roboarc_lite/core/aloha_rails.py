"""Apply the finite ALOHA slider equalities together with the arm's bounded dry-friction rows."""

import mujoco
import numpy as np


def replace_finger_mimics(env):
    """Remove the hard PGS mimic before SDK initialization and bind both measured finger pairs."""
    from pxr import PhysxSchema

    model = env.model
    pairs = {
        (arm + "/left_finger", arm + "/right_finger") for arm in ("left", "right")
    }
    rails = []
    for eid in sorted(env.author.mimics):
        first, second = int(model.eq_obj1id[eid]), int(model.eq_obj2id[eid])
        if (model.joint(first).name, model.joint(second).name) not in pairs:
            continue
        if not (np.all(model.jnt_type[[first, second]] == mujoco.mjtJoint.mjJNT_SLIDE)
                and np.array_equal(model.eq_data[eid, :5], [0, 1, 0, 0, 0])):
            raise ValueError("A finite ALOHA finger rail requires a unit linear coupling between sliders")
        prim = env.author.joints[first].GetPrim()
        if not prim.HasAPI(PhysxSchema.PhysxMimicJointAPI, "rotX"):
            raise RuntimeError(f"Missing finger mimic on {prim.GetPath()}")
        prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotX")
        if prim.HasAPI(PhysxSchema.PhysxMimicJointAPI, "rotX"):
            raise RuntimeError(f"The PhysX mimic remains active on {prim.GetPath()}")
        rails.append(eid)
    if len(rails) != len(pairs):
        raise ValueError("Both pairs of ALOHA finger sliders must be present")
    env.author.mimics.difference_update(rails)
    env.author.force_rail_equalities.update(rails)


def bounded_friction(matrix, bias, limits):
    """Solve the small positive-definite friction system with symmetric force limits."""
    force = np.clip(np.linalg.solve(matrix, -bias), -limits, limits)
    for _ in range(24):
        previous = force.copy()
        for row in range(len(force)):
            residual = bias[row] + matrix[row] @ force
            force[row] = np.clip(force[row] - residual / matrix[row, row], -limits[row], limits[row])
        if np.max(np.abs(force - previous)) < 1e-11:
            break
    return force


class AlohaRailResponse:
    def __init__(self, drive):
        self.drive = drive
        env, view, model = drive.env, drive.view, drive.env.model
        local = {slot: joint for joint, (owner, slot) in env._joint_view.items() if owner is view}
        if set(local) != set(range(view.max_dofs)) or not drive.exact_diagonal:
            raise ValueError("Finite rails require a fixed-base scalar articulation with the exact source diagonal")
        joint_ids = np.array([local[slot] for slot in range(view.max_dofs)])
        if not np.all(model.body_gravcomp[model.jnt_bodyid[joint_ids]] == 1):
            raise ValueError("Expected gravity compensation on the ALOHA links")
        self.source_dofs = model.jnt_dofadr[joint_ids]
        self.friction_limits = model.dof_frictionloss[model.jnt_dofadr[drive.joints]]

        rails = []
        for eid in sorted(env.author.force_rail_equalities):
            first, second = int(model.eq_obj1id[eid]), int(model.eq_obj2id[eid])
            owner, first_slot = env._joint_view[first]
            if owner is view:
                other, second_slot = env._joint_view[second]
                if other is not view or first in env.author.motors.explicit or second in env.author.motors.explicit:
                    raise ValueError("Finite rails require two sliders on the same articulation with an independent servo")
                rails.append((eid, first_slot, second_slot))
        if not rails:
            raise ValueError("No ALOHA finger pair belongs to the arm's dry-friction articulation")
        self.eids, self.first, self.second = np.array(rails).T
        self.sample_positions = drive.env.adapter.sample_rail_motors
        self.dry_forces = None
        self.explicit_motor_force = np.zeros(view.max_dofs, dtype=np.float32)
        self.rail_servos = [
            (slot, joint, int(env.author.motors.servos[joint]))
            for slot, joint in sorted(local.items())
            if slot in self.first or slot in self.second
            if env.author.motors.servos[joint] >= 0
        ]
        self.jacobian = np.zeros((len(rails), view.max_dofs))
        indices = np.arange(len(rails))
        self.jacobian[indices, self.first] = 1
        self.jacobian[indices, self.second] = -1
        source_ref = model.eq_solref[self.eids]
        low, high, width, midpoint, power = model.eq_solimp[self.eids].T
        if not (np.all(source_ref > 0) and np.all((low > 0) & (high < 1) & (low <= high))
                and np.all((width > 0) & (midpoint > 0) & (midpoint < 1) & (power >= 1))):
            raise ValueError("Expected valid positive-time-constant ALOHA slider impedance")

    def sample_position_motors(self):
        """Evaluate the source slider's affine position force at the pre-integration state."""
        drive, model = self.drive, self.drive.env.model
        view = drive.view
        # The passive joint viscosity remains a separate native property.
        stiffness = view.get_dof_stiffnesses().copy()
        damping = view.get_dof_dampings().copy()
        speed_target = view.get_dof_velocity_targets().copy()
        current_effort = view.get_dof_actuation_forces().copy()
        pos, vel = view.get_dof_positions()[0], view.get_dof_velocities()[0]
        self.explicit_motor_force.fill(0)
        for slot, joint, act in self.rail_servos:
            gear = model.actuator_gear[act, 0]
            gain, bias = model.actuator_gainprm[act, 0], model.actuator_biasprm[act]
            q = pos[slot] + model.qpos0[model.jnt_qposadr[joint]]
            position_force = gear * (gain * drive.env._motor_controls[act] + bias[0] + bias[1] * gear * q)
            kv = -bias[2] * gear**2
            requested = position_force - kv * vel[slot]
            lo, hi = np.sort(model.actuator_forcerange[act] * gear)
            stiffness[0, slot] = 0
            saturated = model.actuator_forcelimited[act] and (requested <= lo or requested >= hi)
            if saturated or kv == 0:
                # Clipping in the source removes this motor's velocity derivative for the current substep.
                damping[0, slot] = 0
                self.explicit_motor_force[slot] = np.clip(requested, lo, hi) if saturated else requested
                current_effort[0, slot] += self.explicit_motor_force[slot]
            else:
                damping[0, slot] = kv
                speed_target[0, slot] = position_force / kv
        view.set_dof_stiffnesses(stiffness, drive.idx)
        view.set_dof_dampings(damping, drive.idx)
        view.set_dof_velocity_targets(speed_target, drive.idx)
        view.set_dof_actuation_forces(current_effort, drive.idx)

    def read_efforts(self):
        """Actual paired slider forces in newtons, excluding their separate native position servos."""
        view = self.drive.view
        values = view.get_dof_actuation_forces()[0] - self.explicit_motor_force
        model = self.drive.env.model
        return {
            model.joint(int(model.eq_obj1id[eid])).name: float(values[first])
            for eid, first in zip(self.eids, self.first)
        } | {
            model.joint(int(model.eq_obj2id[eid])).name: float(values[second])
            for eid, second in zip(self.eids, self.second)
        }

    def smooth_force(self, velocity):
        drive, env = self.drive, self.drive.env
        model, data = env.model, env.data
        # Evaluate only the published motor law at the live PhysX state.
        mujoco.mj_fwdActuation(model, data)
        generalized = data.qfrc_actuator.copy()
        for cloth in env.adapter.cloths:
            for body, wrench in cloth.cloth._xfrc.items():
                mujoco.mj_applyFT(model, data, wrench[:3], wrench[3:], data.xipos[body], body, generalized)
        bias_force = drive.view.get_coriolis_and_centrifugal_compensation_forces()[0]
        return generalized[self.source_dofs] - drive.joint_damping * velocity - bias_force

    def target_correction(self, velocity, inverse_mass, implicit_inverse, passive_factor):
        drive = self.drive
        view, model = drive.view, drive.env.model
        slots = drive.slots
        applied = self.smooth_force(velocity)
        active = drive.env.data.eq_active[self.eids].astype(bool)
        rail_force = np.zeros(len(self.eids))
        dry_mass = inverse_mass[np.ix_(slots, slots)]
        dry_system = dry_mass + np.diag(drive.impedance_ratio * dry_mass.diagonal())
        dry_bias = (inverse_mass @ applied)[slots] + drive.velocity_gain * velocity[slots]

        if active.any():
            eids = self.eids[active]
            jacobian = self.jacobian[active]
            position = view.get_dof_positions()[0]
            offset = position[self.first[active]] - position[self.second[active]]
            rate = velocity[self.first[active]] - velocity[self.second[active]]
            low, high, width, midpoint, power = model.eq_solimp[eids].T
            x = np.minimum(1.0, np.abs(offset) / width)
            shape = np.where(x < midpoint, x**power / midpoint**(power - 1),
                             1 - (1 - x)**power / (1 - midpoint)**(power - 1))
            impedance = low + (high - low) * shape
            tau, ratio = model.eq_solref[eids].T
            if not model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE):
                tau = np.maximum(tau, 2 * drive.h)
            reference = -2 * rate / (tau * high) - impedance * offset / (high * tau * ratio)**2

            cross_mass = (inverse_mass @ jacobian.T)[slots]
            rail_system = jacobian @ inverse_mass @ jacobian.T
            rail_system += np.diag(rail_system.diagonal() * (1 - impedance) / impedance)
            rail_bias = jacobian @ inverse_mass @ applied - reference
            # Eliminate the unconstrained slider reaction before capping the dry hinges.
            dry_system -= cross_mass @ np.linalg.solve(rail_system, cross_mass.T)
            dry_bias -= cross_mass @ np.linalg.solve(rail_system, rail_bias)

        friction = bounded_friction(dry_system, dry_bias, self.friction_limits)
        if self.sample_positions:
            self.dry_forces = friction.copy()
        if active.any():
            rail_force[active] = np.linalg.solve(rail_system, -rail_bias - cross_mass.T @ friction)
            applied = applied + jacobian.T @ rail_force[active]
        efforts = view.get_dof_actuation_forces().copy()
        efforts[0, self.first] = rail_force
        efforts[0, self.second] = -rail_force
        view.set_dof_actuation_forces(efforts, drive.idx)

        # Convert the coupled source acceleration into an implicit SDK velocity-drive target.
        smooth = (inverse_mass @ applied)[slots]
        implicit = (implicit_inverse @ applied)[slots]
        implicit_dry = implicit_inverse[np.ix_(slots, slots)]
        return drive.h * (implicit - smooth / passive_factor
                          + (implicit_dry - dry_mass / passive_factor[:, None]) @ friction)
