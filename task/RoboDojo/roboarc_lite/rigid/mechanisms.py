"""Apply the source thread and clock mechanisms to their physical constraint carriers."""

from types import SimpleNamespace

import numpy as np
from pxr import Gf


class Mechanism:
    """The released mechanism owns its event logic. PhysX owns object and carrier dynamics."""

    def __init__(self, env, mechanism):
        self.env = env
        self.mechanism = mechanism
        m = env.model
        self.initial_equalities = m.eq_data.copy()
        self.initial_ranges = m.jnt_range.copy()
        self.initial_geom_pos = m.geom_pos.copy()
        self.initial_masks = np.column_stack((m.geom_contype, m.geom_conaffinity))
        handled = env.author.mimics | env.author.force_rail_equalities
        self.eq = np.array([i for i in range(m.neq) if m.eq_type[i] == 2 and i not in handled], dtype=int)
        self.joint_limits = m.jnt_range.copy()
        self.geom_pos = m.geom_pos.copy()
        self.masks = np.column_stack((m.geom_contype, m.geom_conaffinity))
        self.aux = set()
        # Source intentionally re-indexes the normally unloaded thread / gear carrier at
        # engagement. Never re-index a released part's free joint or a robot DOF.
        for i in range(m.njnt):
            name = m.jnt(i).name or ""
            if name.startswith(
                ("bolt::thr_", "clock::tilt_", "clock::spin_", "clock::click", "clock::tx_", "clock::ty_")
            ):
                self.aux.add(i)
        if hasattr(mechanism, "jq"):
            addr = {int(a) for joints in mechanism.jq.values() for a in joints.values()}
            addr.add(int(mechanism.q_click))
            self.aux.update(i for i in range(m.njnt) if int(m.jnt_qposadr[i]) in addr)
        self.aux = np.array(sorted(self.aux), dtype=int)
        self.force_views = {}
        self.helical_reaction = env._hook("bind_helical_reaction")
        self.spin_joint = None
        self.lock_force = 0.0
        if hasattr(mechanism, "spin_torque"):
            self.spin_joint = int(mechanism.j["thr_h"])
            self.source_spin_torque = mechanism.spin_torque
            # The native reader consumes exactly the lock and dry-friction rows.
            self.spin_rows = SimpleNamespace(
                nefc=2,
                efc_type=np.array(mechanism._ctype),
                efc_id=np.array([mechanism.lock, mechanism.spin_dof]),
                efc_force=np.zeros(2),
            )
            mechanism.spin_torque = self.spin_torque

    def spin_torque(self, data):
        """Feed the released breakaway rule the measured torque carried by its two rows."""
        if self.helical_reaction is not None:
            self.spin_rows.efc_force[:] = [0.0, self.helical_reaction.torque(data)]
            return self.source_spin_torque(self.spin_rows)
        env, source = self.env, self.mechanism
        view, k = env._joint_view[self.spin_joint]
        # PhysX reports the total incoming joint wrench projected onto the spindle.
        # Remove the helical lead and the passive viscous drive. There is no motor
        # or spring on this spindle. The remainder is its constraint + dry friction.
        applied = self.force_views.get(view)
        all_equality_forces = float(applied[0, k]) if applied is not None else 0.0
        total = float(view.get_dof_projected_joint_forces()[0, k])
        viscous = -float(env.model.dof_damping[source.spin_dof] * data.qvel[source.spin_dof])
        self.spin_rows.efc_force[:] = [self.lock_force, total - all_equality_forces - viscous]
        return self.source_spin_torque(self.spin_rows)

    def reset(self):
        """Restore mutable source mechanism parameters and native PhysX switches."""
        e = self.env
        m = e.model
        m.eq_data[:] = self.initial_equalities
        m.jnt_range[:] = self.initial_ranges
        m.geom_pos[:] = self.initial_geom_pos
        m.geom_contype[:] = self.initial_masks[:, 0]
        m.geom_conaffinity[:] = self.initial_masks[:, 1]
        self._switches()
        if self.helical_reaction is not None:
            self.helical_reaction.before_substep()
        self.lock_force = 0.0
        for view, values in self.force_views.items():
            values.fill(0)
            view.set_dof_actuation_forces(values, e._idx)

    def _carriers(self, oldq, oldv):
        env = self.env
        m, d = env.model, env.data
        ji = self.aux
        qa = m.jnt_qposadr[ji]
        va = m.jnt_dofadr[ji]
        changed = ji[(oldq[qa] != d.qpos[qa]) | (oldv[va] != d.qvel[va])]
        if not len(changed):
            return
        by_view = {}
        for j in changed:
            view, k = env._joint_view[j]
            if view not in by_view:
                by_view[view] = (view.get_dof_positions().copy(), view.get_dof_velocities().copy())
            pos, vel = by_view[view]
            pos[0, k] = d.qpos[m.jnt_qposadr[j]] - m.qpos0[m.jnt_qposadr[j]]
            vel[0, k] = d.qvel[m.jnt_dofadr[j]]
        for view, (pos, vel) in by_view.items():
            view.set_dof_positions(pos, env._idx)
            view.set_dof_velocities(vel, env._idx)
        env.simview.update_articulations_kinematic()

    def _switches(self):
        e = self.env
        m = e.model
        for j in np.flatnonzero(np.any(m.jnt_range != self.joint_limits, axis=1)):
            if j in e._joint_view:
                v, k = e._joint_view[j]
                values = v.get_dof_limits().copy()
                values[0, k] = m.jnt_range[j] - m.qpos0[m.jnt_qposadr[j]]
                v.set_dof_limits(values, e._idx)
        self.joint_limits[:] = m.jnt_range
        changed = np.flatnonzero(np.any(self.geom_pos != m.geom_pos, axis=1))
        for g in changed:
            shape = e.author.shapes.get(g)
            if shape is None:
                continue
            if m.body_weldid[m.geom_bodyid[g]] != 0:
                raise ValueError("Mechanism attempted to reposition a movable collision shape")
            # Bed-bolt's static stop is specified in its own static body frame.
            e.stage.GetPrimAtPath(shape).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*m.geom_pos[g].astype(float)))
        self.geom_pos[:] = m.geom_pos
        if not np.array_equal(m.geom_contype, self.masks[:, 0]) or not np.array_equal(
            m.geom_conaffinity, self.masks[:, 1]
        ):
            e.refresh_collision_filters()
            self.masks[:] = np.column_stack((m.geom_contype, m.geom_conaffinity))

    def tick(self):
        e = self.env
        d = e.data
        oldq = d.qpos.copy()
        oldv = d.qvel.copy()
        self.mechanism.tick(e.model, d)
        self._carriers(oldq, oldv)
        self._switches()

    def before_substep(self):
        """Solve the scalar linear equality as a regularized motor force in generalized coordinates.

        MuJoCo's scalar equation is q1 - poly(q2) = 0, with each coordinate relative
        to qpos0. Its negative transpose maps the constraint reaction to both DOFs.
        """
        e = self.env
        m, d = e.model, e.data
        if self.helical_reaction is not None:
            self.helical_reaction.before_substep()
        if not len(self.eq):
            return
        self.lock_force = 0.0
        for arr in self.force_views.values():
            arr.fill(0)
        for eid in self.eq[d.eq_active[self.eq].astype(bool)]:
            ja, jb = int(m.eq_obj1id[eid]), int(m.eq_obj2id[eid])
            coef = m.eq_data[eid, :5]
            aq, av = m.jnt_qposadr[ja], m.jnt_dofadr[ja]
            bpos, bvel, binv = 0.0, 0.0, 0.0
            if jb >= 0:
                bq, bv = m.jnt_qposadr[jb], m.jnt_dofadr[jb]
                bpos = d.qpos[bq] - m.qpos0[bq]
                bvel = d.qvel[bv]
                binv = m.dof_invweight0[bv]
            grad = np.polynomial.polynomial.polyval(bpos, np.arange(1, 5) * coef[1:])
            error = d.qpos[aq] - m.qpos0[aq] - np.polynomial.polynomial.polyval(bpos, coef)
            speed = d.qvel[av] - grad * bvel
            inv = max(float(m.dof_invweight0[av] + grad**2 * binv), 1e-10)
            tau = max(float(m.eq_solref[eid, 0]), 2 * e.sub_dt)
            damping = max(float(m.eq_solref[eid, 1]), 0.01)
            k = 1 / (tau * damping) ** 2
            c = 2 / tau
            force = -(k * error + c * speed) / (inv * (1 + e.sub_dt * c + e.sub_dt**2 * k))
            if self.spin_joint is not None and eid == self.mechanism.lock:
                self.lock_force = float(force)
            for j, f in ((ja, force), (jb, -grad * force)):
                if j < 0 or j not in e._joint_view:
                    continue
                view, k0 = e._joint_view[j]
                if view not in self.force_views:
                    self.force_views[view] = np.zeros((1, view.max_dofs), np.float32)
                self.force_views[view][0, k0] += f
        for v, arr in self.force_views.items():
            v.set_dof_actuation_forces(arr, e._idx)
