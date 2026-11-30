"""Source rod and ball-spring constitutive laws evaluated at measured PhysX poses."""
from fnmatch import fnmatchcase

import numpy as np
from scipy.spatial.transform import Rotation


def matrices(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[:, [1, 2, 3, 0]]).as_matrix()


def rotate(r, v):
    return np.einsum("nij,nj->ni", r, v)


def unrotate(r, v):
    return np.einsum("nji,nj->ni", r, v)


class Clamp:
    def __init__(self, env, ids, config):
        self.config = config
        self.ids = np.asarray(ids, dtype=int)
        self.mass = np.asarray(env.model.body_mass)[self.ids]
        self.inertia = np.asarray(env.model.body_inertia)[self.ids]
        self.local = matrices(np.asarray(env.model.body_iquat)[self.ids])
        self.com = np.asarray(env.model.body_ipos)[self.ids]
        self.activations = 0

    def wrench(self, orientation, velocity, dt):
        v, w = np.asarray(velocity)[:, :3], np.asarray(velocity)[:, 3:]
        v = v + np.cross(w, rotate(orientation, self.com))
        linear_speed = np.linalg.norm(v, axis=1)
        spin = np.linalg.norm(w, axis=1)
        lv, av = self.config["v_m_s"], self.config["w_rad_s"]
        lv_mask = np.maximum(0., 1. - lv / np.maximum(linear_speed, lv))
        av_mask = np.maximum(0., 1. - av / np.maximum(spin, av))
        self.activations += np.count_nonzero(lv_mask) + np.count_nonzero(av_mask)
        factor = -self.config.get("rate", .5) / dt
        rot = orientation @ self.local
        force = (factor * lv_mask * self.mass)[:, None] * v
        torque = (factor * av_mask)[:, None] * rotate(rot, self.inertia * unrotate(rot, w))
        return force, torque


class CapsuleRod:
    def __init__(self, env, name, record, scene_dir):
        from topogym.world.mujoco.rope_chain import RopeChain
        self.source = getattr(env.source_world, "_ropes", {}).get(name)
        if self.source is None:
            self.source = RopeChain(env.source_world, name, record, scene_dir)
            env.source_world._ropes[name] = self.source
        self.ids = self.source.bodies
        config = env.source_world.profile["rope"].get("speed_clamp")
        self.clamp = Clamp(env, self.ids, config) if config else None
        self.name = name
        self.guard = None
        if getattr(self.source, "_tg", None) is not None and hasattr(env, "_free_view"):
            from .tension import TensionGuard
            self.guard = TensionGuard(env, self.source)

    def step(self, env):
        from topogym.world.mujoco.rope_chain import _jr_inv_T, _log_so3
        src = self.source
        _, quat = env.body_poses(self.ids)
        rot = matrices(quat)
        v = np.asarray(env.body_velocities(self.ids))
        if self.guard:
            com = rotate(rot, env.model.body_ipos[self.ids])
            com_vel = v[:, :3] + np.cross(v[:, 3:], com)
            self.guard.measure(env, com_vel)
            if np.any(self.guard.scale > 1.):
                v = np.asarray(env.body_velocities(self.ids))
        relatives = rot[:-1].transpose(0, 2, 1) @ rot[1:]
        theta = _log_so3(src.rest_rel.transpose(0, 2, 1) @ relatives)
        gradient = src.K * theta
        elastic = -_jr_inv_T(theta, gradient)
        angular_rate = unrotate(rot[1:], v[1:, 3:] - v[:-1, 3:])
        world_couples = rotate(rot[1:], elastic - src.C * angular_rate)
        force = np.zeros_like(v[:, :3])
        torque = np.zeros_like(force)
        torque[1:] += world_couples
        torque[:-1] -= world_couples
        if self.clamp:
            f, t = self.clamp.wrench(rot, v, env.sub_dt)
            force += f
            torque += t
        if self.guard:
            self.guard.start(env, com_vel, force)
        env.apply_world_wrenches(self.ids, force, torque)
        src.energy = float(.5 * np.sum(theta * gradient))

    def fem_state(self, env):
        """Material skinning of measured links, including each skin vertex's rotational velocity."""
        src = self.source
        lo, hi, weights, a, b = src._binding()
        positions, quat = env.body_poses(self.ids)
        rot = matrices(quat)
        vel = np.asarray(env.body_velocities(self.ids))
        # The host transforms PhysX center-of-mass velocities to each actor origin.
        linear = vel[:, :3]
        ra, rb = rotate(rot[lo], a), rotate(rot[hi], b)
        pa, pb = np.asarray(positions)[lo] + ra, np.asarray(positions)[hi] + rb
        va = linear[lo] + np.cross(vel[lo, 3:], ra)
        vb = linear[hi] + np.cross(vel[hi, 3:], rb)
        n = len(lo)
        return dict(position_m=pa + weights * (pb - pa), velocity_m_s=va + weights * (vb - va),
                    active=np.ones(n, dtype=bool), material_s_m=src.material_s.copy(),
                    vertex_indices=np.arange(n, dtype=np.int32))


class BallSprings:
    def __init__(self, env, profile):
        import mujoco
        m = env.model
        self.joints = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_BALL)
        self.children = np.asarray(m.jnt_bodyid)[self.joints]
        self.parents = np.asarray(m.body_parentid)[self.children]
        clamp = profile.get("speed_clamp")
        self.clamp = None
        clamp_bodies = []
        if clamp:
            clamp_bodies = [b for b in range(m.nbody) if m.body_weldid[b] and m.body_mass[b] > 0
                            and fnmatchcase(m.body(b).name, clamp["links"])]
            self.clamp = Clamp(env, clamp_bodies, clamp)
        self.drag = None
        drag_bodies = []
        if profile.get("drag"):
            # Retain the source body's selection, including fixed children of moving links.
            self.drag = env.source_world._drag_links(profile["drag"])
            drag_bodies = self.drag[0]
        self.ids = np.unique(np.concatenate((self.children, self.parents, clamp_bodies, drag_bodies)).astype(int))
        self.cidx = np.searchsorted(self.ids, self.children)
        self.pidx = np.searchsorted(self.ids, self.parents)
        self.clamp_indices = np.searchsorted(self.ids, clamp_bodies)
        self.drag_indices = np.searchsorted(self.ids, drag_bodies)
        self.dofs = m.jnt_dofadr[self.joints, None] + np.arange(3)
        self.qidx = m.jnt_qposadr[self.joints, None] + np.arange(4)
        plastic = profile.get("plastic")
        self.plastic = None
        if plastic:
            # The source model already holds the public birth's plastic rest orientations.
            self.plastic = env.source_world._plastic
            if m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
                # implicitfast solves (M + dt*D) delta_v = dt*(f - D*v).
                # mj_passive below supplies the right side's viscous torque. The
                # extra diagonal inertia supplies the velocity derivative inside
                # PhysX's joint solve, including impulses on neighboring links.
                for _, view, _, _, ball in env.arts:
                    if ball:
                        source_dofs, slots = ball[4:6]
                        armature = view.get_dof_armatures().copy()
                        armature[0, slots] = m.dof_armature[source_dofs] + env.sub_dt * m.dof_damping[source_dofs]
                        view.set_dof_armatures(np.ascontiguousarray(armature, np.float32), env._idx)

    def step(self, env):
        import mujoco
        from topogym.world.mujoco.world import MujocoWorld
        m, d = env.model, env.data
        if self.plastic:
            MujocoWorld._plastic_return(env.source_world, self.plastic)
        # mj_passive only evaluates the constitutive law at the measured joints.
        # PhysX consumes the resulting world couples and integrates every actor.
        mujoco.mj_passive(m, d)
        # PhysX already suppresses gravity on bodies with source gravcomp=1.
        # Their generalized compensation torque is included in mj_passive.
        passive = d.qfrc_passive[self.dofs] - d.qfrc_gravcomp[self.dofs]
        couples = np.einsum("nij,ni->nj", d.cdof[self.dofs, :3], passive)
        torque = np.zeros((len(self.ids), 3))
        np.add.at(torque, self.cidx, couples)
        np.add.at(torque, self.pidx, -couples)
        force = np.zeros_like(torque)
        if self.clamp:
            ids = self.clamp.ids
            _, quat = env.body_poses(ids)
            f, t = self.clamp.wrench(matrices(quat), env.body_velocities(ids), env.sub_dt)
            force[self.clamp_indices] += f
            torque[self.clamp_indices] += t
        if self.drag is not None:
            bodies, roots, coefficient = self.drag
            if env.substep % env.substeps == 0:
                # Sample COM velocities once at the released physics-tick boundary.
                # Every rigid substep of that tick receives the same world force.
                motion = d.cvel[bodies]
                com_velocity = motion[:, 3:] + np.cross(motion[:, :3], d.xipos[bodies] - d.subtree_com[roots])
                self.drag_force = -coefficient * np.linalg.norm(com_velocity, axis=1)[:, None] * com_velocity
            force[self.drag_indices] += self.drag_force
        dynamic = np.asarray(m.body_weldid)[self.ids] != 0
        env.apply_world_wrenches(self.ids[dynamic], force[dynamic], torque[dynamic])
