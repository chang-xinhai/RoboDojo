"""Native PhysX integration with live MJCF-indexed kinematic readback."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .author import Author, axis_rotation, quat, vec


def _f32(x):
    return np.ascontiguousarray(x, dtype=np.float32)


class MJCFPhysX:
    def __init__(
        self, xml_path, app, assets_root=None, physics_dt=None, substeps=1, model=None, adapter=None, data=None
    ):
        from isaacsim.core.api import World
        from isaacsim.core.experimental.utils.stage import create_new_stage
        import omni.physics.tensors as tensors
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdLux, UsdUtils

        self.app, self.adapter = app, adapter
        if model is None:
            if Path(xml_path).is_dir():
                from topogym.world.mujoco.scene import load_scene

                model, _ = load_scene(xml_path, robot_asset_root=assets_root)
            else:
                model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model = model
        self.data = data if data is not None else mujoco.MjData(model)
        self.sub_dt = float(physics_dt or model.opt.timestep)
        self.dt = self.sub_dt
        self.substeps = int(substeps)
        self.stage = create_new_stage()
        self.sim = World(
            stage_units_in_meters=1, physics_dt=self.sub_dt, rendering_dt=self.sub_dt * self.substeps, device="cpu"
        )
        self.stage = self.sim.stage
        self.sim.get_physics_context().set_gravity(float(model.opt.gravity[2]))
        self.sim.get_physics_context().set_friction_correlation_distance(0.001)
        self.sim.get_physics_context().set_friction_offset_threshold(0.0001)
        self.author = Author(self)
        self.body_paths = {model.body(b).name: path for b, path in self.author.paths.items()}
        self.geom_paths = {model.geom(g).name: path for g, path in self.author.shapes.items()}
        self.contacts, self.tick, self.substep = [], 0, 0
        self.action = self.data.ctrl.copy()
        self._initial = (
            self.data.qpos.copy(),
            self.data.qvel.copy(),
            self.data.ctrl.copy(),
            self.data.eq_active.copy(),
        )
        UsdLux.DomeLight.Define(self.stage, "/World/Environment").CreateIntensityAttr(500)
        self._hook("author")
        self._subscription = get_physx_simulation_interface().subscribe_full_contact_report_events(self._contact_report)
        self.sim.reset()
        self.simview = tensors.create_simulation_view(
            "numpy", stage_id=UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        )
        self.simview.set_subspace_roots("/")
        self.arts, self.free = [], []
        self._idx = np.array([0], np.int32)
        self._bind()
        self._previous_eq = model.eq_active0.copy()
        self._collision_hash = None
        self._base_reset(*self._initial[:3])

    def _hook(self, name, *args):
        callback = getattr(self.adapter, name, None)
        if callback is not None:
            return callback(self, *args)

    def _bind(self):
        m, a = self.model, self.author
        self._body_views = {}
        self._sensor_indices = {}
        for root, owners in a.owners_of_root.items():
            rigid = [b for b in owners if b in a.rigid]
            if not rigid:
                continue
            articulated = len(owners) > 1 or (m.body_jntnum[root] and m.jnt_type[m.body_jntadr[root]] != 0)
            if articulated:
                view = self.simview.create_articulation_view(f"/World/MJCF/r{root}")
                if view.count != 1:
                    raise RuntimeError(f"Missing PhysX articulation for MJCF root {root}")
                meta = view.shared_metatype
                for eid, (_, path, sensor_root) in self.author.sensors.items():
                    if sensor_root == root:
                        self._sensor_indices[eid] = (view, meta.link_names.index(path.rsplit("/", 1)[-1]))
                indices, joint_ids = [], []
                armature = view.get_dof_armatures().copy()
                self._joint_view = getattr(self, "_joint_view", {})
                ball = {}
                ball_dofs = {}
                friction = view.get_dof_friction_properties().copy()
                for k, name in enumerate(meta.dof_names):
                    stem = name.split(":")[0].split("_")[0]
                    if stem not in a.joints_by_name:
                        continue
                    j = a.joints_by_name[stem]
                    b = int(m.jnt_bodyid[j])
                    friction[0, k, :2] = m.dof_frictionloss[m.jnt_dofadr[j]]
                    if j in a.robotiq_finger_drives:
                        friction[0, k, 2] = m.dof_damping[m.jnt_dofadr[j]]
                    armature[0, k] = m.dof_armature[m.jnt_dofadr[j]]
                    self._joint_view[j] = (view, k)
                    if int(m.jnt_type[j]) == 1:
                        ball[b] = j
                        ball_dofs.setdefault(b, []).append(k)
                    else:
                        indices.append(k)
                        joint_ids.append(j)
                view.set_dof_armatures(armature, self._idx)
                view.set_dof_friction_properties(friction, self._idx)
                if ball:
                    bodies = np.array(list(ball))
                    parents = a.owner[m.body_parentid[bodies]]
                    lookup = {name: i for i, name in enumerate(meta.link_names)}
                    child = np.array([lookup[f"b{b}"] for b in bodies])
                    par = np.array([lookup[f"b{b}" if b else "static_base"] for b in parents])
                    rb = Rotation.from_quat(np.roll(a.neutral.xquat[bodies], -1, axis=1))
                    rp = Rotation.from_quat(np.roll(a.neutral.xquat[parents], -1, axis=1))
                    bj = np.array(list(ball.values()))
                    ball = (
                        child,
                        par,
                        rb.inv() * rp,
                        m.jnt_qposadr[bj][:, None] + np.arange(4),
                        m.jnt_dofadr[bj][:, None] + np.arange(3),
                        np.array([ball_dofs[b] for b in bodies]),
                        Rotation.concatenate([axis_rotation(axis) for axis in m.jnt_axis[bj]]),
                    )
                ji = np.array(joint_ids, dtype=int)
                self.arts.append((root, view, np.array(indices, dtype=int), ji, ball))
            elif m.body_jntnum[root]:
                self.free.append(root)
        self._free_bodies = np.array(self.free, dtype=int)
        self._free_view = None
        if self.free:
            paths = [a.paths[b] for b in self.free]
            self._free_view = self.simview.create_rigid_body_view(paths)
            if self._free_view.count != len(paths):
                raise RuntimeError("Incomplete PhysX free body view")
            returned = self._free_view.prim_paths
            self._free_bodies = np.array([int(p.rsplit("/b", 1)[1]) for p in returned], dtype=int)
        self._act_j = np.full(m.njnt, -1, dtype=int)
        for i, (typ, ids) in enumerate(zip(m.actuator_trntype, m.actuator_trnid)):
            if int(typ) == 0:
                self._act_j[ids[0]] = i

    def _body_id(self, body):
        return int(self.model.body(body).id) if isinstance(body, str) else int(body)

    def _contact_report(self, headers, data, friction):
        if not getattr(self, "_collect_contacts", True):
            return
        from pxr import PhysicsSchemaTools

        ids = self.author.shape_ids
        cache = getattr(self, "_shape_handles", None)
        if cache is None:
            cache = self._shape_handles = {}
        invdt = 1.0 / self.sub_dt
        bid = self.model.geom_bodyid
        for hdr in headers:
            if not hdr.num_contact_data:
                continue
            raw_a, raw_b = hdr.collider0, hdr.collider1
            if raw_a not in cache:
                cache[raw_a] = ids.get(str(PhysicsSchemaTools.intToSdfPath(raw_a)))
            if raw_b not in cache:
                cache[raw_b] = ids.get(str(PhysicsSchemaTools.intToSdfPath(raw_b)))
            a, b = cache[raw_a], cache[raw_b]
            if a is None or b is None:
                continue
            ba, bb = int(bid[a]), int(bid[b])
            rows = []
            for i in range(hdr.contact_data_offset, hdr.contact_data_offset + hdr.num_contact_data):
                c = data[i]
                n = c.normal
                cn = (n.x, n.y, n.z)
                p = c.position
                pos = (p.x, p.y, p.z)
                imp = c.impulse
                if isinstance(imp, (float, int)):
                    ix, iy, iz = imp * cn[0], imp * cn[1], imp * cn[2]
                else:
                    ix, iy, iz = imp.x, imp.y, imp.z
                rows.append(
                    dict(
                        geom_a=a,
                        geom_b=b,
                        link_a=ba,
                        link_b=bb,
                        position_m=pos,
                        normal=cn,
                        separation_m=float(c.separation),
                        impulse_ns=(ix, iy, iz),
                        force_n=[ix * invdt, iy * invdt, iz * invdt],
                    )
                )
            for i in range(hdr.friction_anchors_offset, hdr.friction_anchors_offset + hdr.num_friction_anchors_data):
                anch = friction[i]
                p = anch.position
                v = anch.impulse
                nearest = min(
                    rows,
                    key=lambda r: (
                        (r["position_m"][0] - p.x) ** 2
                        + (r["position_m"][1] - p.y) ** 2
                        + (r["position_m"][2] - p.z) ** 2
                    ),
                )
                f = nearest["force_n"]
                f[0] += v.x * invdt
                f[1] += v.y * invdt
                f[2] += v.z * invdt
            self.contacts.extend(rows)

    def _base_reset(self, qpos=None, qvel=None, ctrl=None, time=0.0):
        m, d = self.model, self.data
        q = np.asarray(self._initial[0] if qpos is None else qpos).copy()
        v = np.asarray(self._initial[1] if qvel is None else qvel).copy()
        u = np.asarray(self._initial[2] if ctrl is None else ctrl).copy()
        d.qpos[:] = q
        d.qvel[:] = v
        d.ctrl[:] = u
        d.time = float(time)
        d.eq_active[:] = self._initial[3]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        for root, view, k, ji, ball in self.arts:
            qq = view.get_dof_positions().copy()
            vv = np.zeros_like(qq)
            qa = m.jnt_qposadr[ji]
            va = m.jnt_dofadr[ji]
            qq[0, k] = q[qa] - m.qpos0[qa]
            vv[0, k] = v[va]
            if ball:
                _, _, _, aq, av, slots, basis = ball
                desired = Rotation.from_quat(np.roll(q[aq], -1, axis=1))
                qq[0, slots] = basis.inv().apply(desired.as_rotvec())
                vv[0, slots] = basis.inv().apply(v[av])
            view.set_dof_positions(_f32(qq), self._idx)
            view.set_dof_velocities(_f32(vv), self._idx)
            if m.body_jntnum[root] and m.jnt_type[m.body_jntadr[root]] == 0:
                view.set_root_transforms(_f32(np.r_[d.xpos[root], np.roll(d.xquat[root], -1)][None]), self._idx)
                j = m.body_jntadr[root]
                adr = m.jnt_dofadr[j]
                root_rotation = Rotation.from_quat(np.roll(d.xquat[root], -1))
                omega = root_rotation.apply(v[adr + 3 : adr + 6])
                offset = root_rotation.apply(self.author.center_of_mass[root])
                view.set_root_velocities(
                    _f32(np.r_[v[adr : adr + 3] + np.cross(omega, offset), omega][None]), self._idx
                )
        if self._free_view is not None:
            b = self._free_bodies
            p = np.concatenate([d.xpos[b], np.roll(d.xquat[b], -1, axis=1)], axis=1)
            adr = m.jnt_dofadr[m.body_jntadr[b]]
            vs = v[adr[:, None] + np.arange(6)]
            vs[:, 3:] = Rotation.from_quat(p[:, 3:]).apply(vs[:, 3:])
            # PhysX rigid tensor linear velocity is at the centre of mass.
            vs[:, :3] += np.cross(vs[:, 3:], Rotation.from_quat(p[:, 3:]).apply(self.author.center_of_mass[b]))
            ix = np.arange(len(b), dtype=np.int32)
            self._free_view.set_transforms(_f32(p), ix)
            self._free_view.set_velocities(_f32(vs), ix)
        self.contacts = []
        self.substep = 0
        self.tick = 0
        self.set_action(u)
        self.simview.update_articulations_kinematic()
        self.sync_shadow()
        for i, (joint, *_) in self.author.constraints.items():
            joint.GetJointEnabledAttr().Set(bool(d.eq_active[i]))
        self._previous_eq = d.eq_active.copy()

    def reset(self, qpos=None, qvel=None, ctrl=None, time=0.0):
        self._base_reset(qpos, qvel, ctrl, time)
        self._hook("initialize")

    def set_action(self, action):
        m, d = self.model, self.data
        u = np.asarray(action, dtype=float)
        if u.shape != (m.nu,) or not np.isfinite(u).all():
            raise ValueError(f"Expected {m.nu} finite MJCF controls")
        d.ctrl[:] = u
        self.action = u.copy()
        for _, view, k, ji, _ in self.arts:
            target = np.zeros((1, view.max_dofs), np.float32)
            qa = m.jnt_qposadr[ji]
            target[0, k] = m.qpos_spring[qa] - m.qpos0[qa]
            act = self._act_j[ji]
            enable = act >= 0
            if enable.any():
                ai = act[enable]
                eff_gear = m.actuator_gear[ai, 0]
                # Affine position servos have F=g*u+b1*q+b2*qd.
                gain = m.actuator_gainprm[ai, 0]
                bias = m.actuator_biasprm[ai, 1]
                desired = np.divide(gain * u[ai], -bias, out=np.zeros_like(gain), where=bias != 0) / np.where(
                    eff_gear == 0, 1, eff_gear
                )
                target[0, k[enable]] = desired - m.qpos0[qa[enable]]
            view.set_dof_position_targets(target, self._idx)

    def sync_shadow(self):
        m, d = self.model, self.data
        for root, view, k, ji, ball in self.arts:
            if len(ji):
                qa = m.jnt_qposadr[ji]
                va = m.jnt_dofadr[ji]
                d.qpos[qa] = view.get_dof_positions()[0, k] + m.qpos0[qa]
                d.qvel[va] = view.get_dof_velocities()[0, k]
            if m.body_jntnum[root] and m.jnt_type[m.body_jntadr[root]] == 0:
                self._read_free(np.array([root]), view.get_root_transforms(), view.get_root_velocities())
            if ball:
                child, parent, neutral_inverse, qa, va, _, _ = ball
                pp = view.get_link_transforms()[0, :, 3:]
                vv = view.get_link_velocities()[0, :, 3:]
                rb = Rotation.from_quat(pp[child])
                rp = Rotation.from_quat(pp[parent])
                d.qpos[qa] = np.roll((neutral_inverse * rp.inv() * rb).as_quat(), 1, axis=1)
                d.qvel[va] = rb.inv().apply(vv[child] - vv[parent])
        if self._free_view is not None:
            self._read_free(self._free_bodies, self._free_view.get_transforms(), self._free_view.get_velocities())
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        if m.nu:
            # Populate the source-format actuator-only diagnostic from the live
            # PhysX q, qvel and applied ctrl. These kinematic and constitutive
            # evaluations do not integrate the source world or solve contacts.
            if m.ntendon:
                mujoco.mj_tendon(m, d)
            mujoco.mj_transmission(m, d)
            for axis, (start, count) in enumerate(zip(d.moment_rowadr, d.moment_rownnz)):
                row = slice(start, start + count)
                d.actuator_velocity[axis] = d.actuator_moment[row] @ d.qvel[d.moment_colind[row]]
            mujoco.mj_fwdActuation(m, d)
        return d

    def _read_free(self, b, p, v):
        m, d = self.model, self.data
        xyzw = p[:, 3:]
        rot = Rotation.from_quat(xyzw)
        q = m.jnt_qposadr[m.body_jntadr[b]][:, None]
        vv = m.jnt_dofadr[m.body_jntadr[b]][:, None]
        d.qpos[q + np.arange(7)] = np.c_[p[:, :3], np.roll(xyzw, 1, axis=1)]
        linear = v[:, :3] - np.cross(v[:, 3:], rot.apply(self.author.center_of_mass[b]))
        d.qvel[vv + np.arange(6)] = np.c_[linear, rot.inv().apply(v[:, 3:])]

    def _view(self, b):
        if b not in self._body_views:
            self._body_views[b] = self.simview.create_rigid_body_view(self.author.paths[b])
        return self._body_views[b]

    def body_pose(self, body):
        b = self._body_id(body)
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def body_poses(self, ids):
        ids = np.array([self._body_id(x) for x in ids])
        return self.data.xpos[ids].copy(), self.data.xquat[ids].copy()

    def body_velocities(self, ids):
        b = np.array([self._body_id(x) for x in ids])
        d = self.data
        w = d.cvel[b, :3]
        v = d.cvel[b, 3:] + np.cross(w, d.xpos[b] - d.subtree_com[self.model.body_rootid[b]])
        return np.c_[v, w]

    def apply_world_wrenches(self, ids, forces, torques):
        """Apply world-frame forces and couples at each source body's inertial centre."""
        ids = tuple(self._body_id(x) for x in ids)
        if not ids:
            return
        cache = getattr(self, "_force_views", None)
        if cache is None:
            cache = self._force_views = {}
        binding = cache.get(ids)
        if binding is None:
            owners = self.author.owner[list(ids)]
            view = self.simview.create_rigid_body_view([self.author.paths[i] for i in sorted(set(owners))])
            lookup = {p: i for i, p in enumerate(view.prim_paths)}
            order = np.array([lookup[self.author.paths[b]] for b in owners])
            neutral = self.author.neutral
            frames = Rotation.from_quat(np.roll(neutral.xquat[owners], -1, axis=1))
            source_centres = frames.inv().apply(neutral.xipos[list(ids)] - neutral.xpos[owners])
            offsets = source_centres - self.author.center_of_mass[owners]
            binding = (view, order, offsets if np.any(abs(offsets) > 1e-12) else None)
            cache[ids] = binding
        view, order, offsets = binding
        forces = np.asarray(forces)
        moments = np.asarray(torques)
        if offsets is not None:
            # Multiple fixed MJCF children can share one physical rigid body.
            # A force at a child's own COM also exerts a moment about the aggregate COM.
            frame = Rotation.from_quat(view.get_transforms()[order, 3:])
            moments = moments + np.cross(frame.apply(offsets), forces)
        f = np.zeros((view.count, 3), np.float32)
        t = np.zeros_like(f)
        np.add.at(f, order, forces)
        np.add.at(t, order, moments)
        view.apply_forces_and_torques_at_position(f, t, None, np.arange(view.count, dtype=np.int32), True)

    def apply_force(self, body, force_world, torque_world=(0.0, 0.0, 0.0)):
        self.apply_world_wrenches([body], [force_world], [torque_world])

    def set_weld(self, eq, enabled, preserve_pose=True):
        eid = int(self.model.eq(eq).id) if isinstance(eq, str) else int(eq)
        if eid not in self.author.constraints:
            raise KeyError(f"Cannot bind equality {eq}")
        j, a, b, ma, mb = self.author.constraints[eid]
        if enabled and eid in self.author.sensors and j.GetPrim().GetTypeName() != "PhysicsJoint":
            from .grasp import weld

            j = weld(self.stage, j.GetPath(), self.model.eq_solref[eid], self.model.eq_solimp[eid])
            self.author.constraints[eid] = (j, a, b, ma, mb)
        if enabled and preserve_pose:
            origin = self.data.xpos[ma]
            basis = Rotation.from_quat(np.roll(self.data.xquat[ma], -1))
            for i, body in enumerate((a, b)):
                pos = self.data.xpos[body] if body else np.zeros(3)
                rot = Rotation.from_quat(np.roll(self.data.xquat[body], -1)) if body else Rotation.identity()
                getattr(j, f"GetLocalPos{i}Attr")().Set(vec(rot.inv().apply(origin - pos)))
                getattr(j, f"GetLocalRot{i}Attr")().Set(quat(rot.inv() * basis))
        j.GetJointEnabledAttr().Set(bool(enabled))
        self.data.eq_active[eid] = int(enabled)
        self._previous_eq[eid] = int(enabled)

    def refresh_collision_filters(self):
        self.author.live_masks.update()

    def _advance(self, read=True):
        self._hook("before_substep")
        self.contacts = []
        needs_contacts = getattr(self.adapter, "needs_contacts", None)
        self._collect_contacts = bool(needs_contacts(self)) if needs_contacts else True
        needs_shadow = getattr(self.adapter, "needs_full_shadow", None)
        if needs_shadow:
            read = read and bool(needs_shadow(self))
        self.sim.step(render=False)
        self.data.time += self.sub_dt
        self.substep += 1
        if read:
            self.sync_shadow()
        self._hook("after_substep")

    def step(self, action, substeps=None):
        self.set_action(action)
        for _ in range(self.substeps if substeps is None else substeps):
            self._advance()
        self.tick += 1
        return self.data

    def sync_render(self):
        import omni.physx

        self._hook("sync_render")
        self.simview.update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(False, True, True, False)

    def close(self):
        self._subscription = None
        self.sim.stop()
        self.sim.clear_instance()
