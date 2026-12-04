"""Native PhysX integration with live MJCF-indexed kinematic readback."""

from operator import index
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .author import Author, axis_rotation, quat, vec


def _f32(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def _positive_steps(value):
    if isinstance(value, (bool, np.bool_)) or index(value) < 1:
        raise ValueError("Physics substeps must be a positive integer")
    return index(value)


class MJCFPhysX:
    def __init__(
        self, xml_path, app, assets_root=None, physics_dt=None, substeps=1, model=None, adapter=None, data=None
    ):
        from isaacsim.core.api import World
        from isaacsim.core.experimental.utils.stage import create_new_stage
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdLux, UsdPhysics, UsdUtils

        self.app, self.adapter = app, adapter
        self.angular_friction = None
        if model is None:
            if Path(xml_path).is_dir():
                from topogym.world.mujoco.scene import load_scene

                model, _ = load_scene(xml_path, robot_asset_root=assets_root)
            else:
                model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model = model
        self.data = data if data is not None else mujoco.MjData(model)
        self.sub_dt = float(model.opt.timestep if physics_dt is None else physics_dt)
        if not np.isfinite(self.sub_dt) or self.sub_dt <= 0:
            raise ValueError("Physics timestep must be finite and positive")
        self.dt = self.sub_dt
        self.substeps = _positive_steps(substeps)
        self.stage = create_new_stage()
        self.sim = World(
            stage_units_in_meters=1, physics_dt=self.sub_dt, rendering_dt=self.sub_dt * self.substeps, device="cpu"
        )
        self.stage = self.sim.stage
        self._stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        scene = UsdPhysics.Scene(self.sim.get_physics_context().get_current_physics_scene_prim())
        gravity = model.opt.gravity
        magnitude = float(np.linalg.norm(gravity))
        scene.CreateGravityMagnitudeAttr(magnitude)
        scene.CreateGravityDirectionAttr(vec(gravity / magnitude if magnitude else (0, 0, -1)))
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
        if getattr(self, "aloha_robot", False):
            from ..deformable.opposed_pads import apply_opposed_pad_response

            self.opposed_pad_pairs = apply_opposed_pad_response(self)
        from .convex_envelopes import install

        install(self.author)
        self.native_spin_colliders = frozenset()
        self.native_spin_pairs = frozenset()
        self._hook("finalize_contact_shapes")
        if getattr(self, "instance", {}).get("simulator", {}).get("task_id") == "cast_keyhole":
            from ..rigid.keyhole_material import apply_keyhole_contact

            apply_keyhole_contact(self.author)
        if self.native_spin_colliders or self.native_spin_pairs:
            registered = self.author.shape_ids.keys()
            if not self.native_spin_colliders <= registered:
                raise ValueError("Native torsional patches require registered physical collider paths")
            covered = set()
            for first, second in self.native_spin_pairs:
                if first >= second or first not in registered or second not in registered:
                    raise ValueError("Native spin pairs must contain two sorted, distinct physical collider paths")
                anchors = self.native_spin_colliders.intersection((first, second))
                if not anchors:
                    raise ValueError("Each native spin pair requires a collider with a torsional patch")
                covered.update(anchors)
            if covered != self.native_spin_colliders:
                raise ValueError("Every enabled torsional patch must have a registered counterpart")
        angular_enabled = getattr(self, "aloha_pad_response", False) or getattr(
            adapter, "angular_contact_friction", False
        )
        if angular_enabled:
            # Native torsional patches and the source angular law both act about the contact normal.
            for path in self.author.shape_ids:
                if path in self.native_spin_colliders:
                    continue
                shape = self.stage.GetPrimAtPath(path)
                for key in ("physxCollision:torsionalPatchRadius", "physxCollision:minTorsionalPatchRadius"):
                    attribute = shape.GetAttribute(key)
                    if attribute and attribute.HasAuthoredValue() and attribute.Get():
                        attribute.Set(0.0)
        self._subscription = get_physx_simulation_interface().subscribe_full_contact_report_events(self._contact_report)
        self._idx = np.array([0], np.int32)
        self._restart_solver(angular_enabled)
        self._previous_eq = model.eq_active0.copy()
        self._original_joint_frames = {}
        self._collision_hash = None
        self._base_reset(*self._initial[:3])

    def _restart_solver(self, angular_enabled):
        """Discard PhysX contact caches and bind tensors to the same USD stage."""
        import omni.physics.tensors as tensors

        self.sim.reset()
        self.simview = tensors.create_simulation_view("numpy", stage_id=self._stage_id)
        self.simview.set_subspace_roots("/")
        self.arts, self.free = [], []
        self._force_views, self._shape_handles, self._joint_view = {}, {}, {}
        self._bind()
        if angular_enabled:
            from .angular_friction import AngularFriction

            self.angular_friction = AngularFriction(self)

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
                    if j in a.motors.joints:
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
            if hdr.stage_id != self._stage_id or not hdr.num_contact_data:
                continue
            raw_a, raw_b = hdr.collider0, hdr.collider1
            if raw_a not in cache:
                path = str(PhysicsSchemaTools.intToSdfPath(raw_a))
                cache[raw_a] = (ids.get(path), path)
            if raw_b not in cache:
                path = str(PhysicsSchemaTools.intToSdfPath(raw_b))
                cache[raw_b] = (ids.get(path), path)
            (a, path_a), (b, path_b) = cache[raw_a], cache[raw_b]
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
                        collider_a=path_a,
                        collider_b=path_b,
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
        q = np.asarray(self._initial[0] if qpos is None else qpos, dtype=float).copy()
        v = np.asarray(self._initial[1] if qvel is None else qvel, dtype=float).copy()
        u = np.asarray(self._initial[2] if ctrl is None else ctrl, dtype=float).copy()
        time = float(time)
        for name, array, n in (("qpos", q, m.nq), ("qvel", v, m.nv), ("ctrl", u, m.nu)):
            if array.shape != (n,) or not np.isfinite(array).all():
                raise ValueError(f"Expected {n} finite values for reset {name}")
        if not np.isfinite(time):
            raise ValueError("Reset time must be finite")
        spherical = m.jnt_type <= int(mujoco.mjtJoint.mjJNT_BALL)
        offsets = m.jnt_qposadr[spherical] + 3 * (m.jnt_type[spherical] == int(mujoco.mjtJoint.mjJNT_FREE))
        if np.any(~np.any(q[offsets[:, None] + np.arange(4)], axis=1)):
            raise ValueError("Reset joint quaternions must be nonzero")
        d.qpos[:] = q
        d.qvel[:] = v
        d.ctrl[:] = u
        d.time = time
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
        if stream := getattr(self, "contact_wrench_stream", None):
            stream.reset()
        self.contacts = []
        self.substep = 0
        self.tick = 0
        self.set_action(u)
        self.simview.update_articulations_kinematic()
        self.sync_shadow()
        for eid, frames in self._original_joint_frames.items():
            joint = self.author.constraints[eid][0]
            for i, (position, rotation) in enumerate(frames):
                getattr(joint, f"GetLocalPos{i}Attr")().Set(position)
                getattr(joint, f"GetLocalRot{i}Attr")().Set(rotation)
        self._original_joint_frames.clear()
        for i, (joint, *_) in self.author.constraints.items():
            joint.GetJointEnabledAttr().Set(bool(d.eq_active[i]))
        self._previous_eq = d.eq_active.copy()

    def reset(self, qpos=None, qvel=None, ctrl=None, time=0.0):
        self._base_reset(qpos, qvel, ctrl, time)
        self._hook("initialize")

    def cold_reset(self, qpos=None, qvel=None, ctrl=None, time=0.0):
        """Restore the physical coordinates and rebuild the solver on the same stage."""
        self._base_reset(qpos, qvel, ctrl, time)
        self._hook("before_solver_restart")
        self._publish_rigid_transforms()
        # Tensor range updates (for example a moving ratchet stop) are not USD opinions.
        # Keep the limits actually in force when replacing the articulation views.
        limits = {root: view.get_dof_limits().copy() for root, view, *_ in self.arts}
        self._restart_solver(self.angular_friction is not None)
        for root, view, *_ in self.arts:
            if not np.array_equal(view.get_dof_limits(), limits[root]):
                view.set_dof_limits(limits[root], self._idx)
        if mechanism := getattr(self, "mechanism", None):
            mechanism.force_views.clear()
            mechanism.lock_force = 0.0
        # Task subclasses expose their own episode-level reset() signatures.
        MJCFPhysX.reset(self, qpos, qvel, ctrl, time)
        self._publish_rigid_transforms()

    def set_action(self, action):
        m, d = self.model, self.data
        u = np.asarray(action, dtype=float)
        if u.shape != (m.nu,) or not np.isfinite(u).all():
            raise ValueError(f"Expected {m.nu} finite MJCF controls")
        d.ctrl[:] = u
        self.action = u.copy()
        motors = self.author.motors
        self._motor_controls = motors.controls(u)
        for _, view, k, ji, _ in self.arts:
            target = np.zeros((1, view.max_dofs), np.float32)
            qa = m.jnt_qposadr[ji]
            target[0, k] = m.qpos_spring[qa] - m.qpos0[qa]
            act = motors.servos[ji]
            enable = act >= 0
            if enable.any():
                ai = act[enable]
                desired = motors.targets(self._motor_controls, ai)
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
        if enabled and eid not in self._original_joint_frames:
            self._original_joint_frames[eid] = tuple(
                (getattr(j, f"GetLocalPos{i}Attr")().Get(), getattr(j, f"GetLocalRot{i}Attr")().Get()) for i in range(2)
            )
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
        elif (
            enabled
            and self.model.eq_type[eid] == mujoco.mjtEq.mjEQ_WELD
            and (self.model.eq_objtype[eid] == mujoco.mjtObj.mjOBJ_BODY)
        ):
            frames = self.author.body_weld_frames(eid, ma, mb, a, b)
            if eid in self.author.sensors:
                # The stored weld frames are expressed in body2's axes.
                # Sensor grasps acquire both drive frames in the hand's axes.
                # Recover the same common basis without zeroing the saved residual.
                hand_basis = Rotation.from_quat(np.roll(self.model.eq_data[eid, 6:10], -1)).inv()
                frames = tuple((position, orientation * hand_basis) for position, orientation in frames)
            for i, (position, orientation) in enumerate(frames):
                getattr(j, f"GetLocalPos{i}Attr")().Set(vec(position))
                getattr(j, f"GetLocalRot{i}Attr")().Set(quat(orientation))
        j.GetJointEnabledAttr().Set(bool(enabled))
        self.data.eq_active[eid] = int(enabled)
        self._previous_eq[eid] = int(enabled)

    def refresh_collision_filters(self):
        self.author.live_masks.update()
        if self.angular_friction is not None:
            self.angular_friction.filters_changed = True

    def _advance(self, read=True, sample_drive_effort=False, report_contact_wrenches=True):
        self._hook("before_substep")
        if self.author.motors.explicit:
            self.author.motors.apply_explicit(self)
        if self.angular_friction is not None:
            self.angular_friction.apply(self.contacts)
        self.contacts = []
        needs_contacts = getattr(self.adapter, "needs_contacts", None)
        self._collect_contacts = (
            self.angular_friction is not None or needs_contacts is None or bool(needs_contacts(self))
        )
        needs_shadow = getattr(self.adapter, "needs_full_shadow", None)
        if needs_shadow:
            read = read and bool(needs_shadow(self))
        if sample_drive_effort:
            # The published puzzle tick pairs the final substep's drive load
            # with its contacts, then publishes the integrated positions.
            self._last_substep_effort = self.sync_shadow().qfrc_actuator.copy()
        stream = getattr(self, "contact_wrench_stream", None) if report_contact_wrenches else None
        if stream is not None:
            stream.begin()
        self.sim.step(render=False)
        self.data.time += self.sub_dt
        self.substep += 1
        if stream is not None:
            stream.finish(self.substep, self.data.time)
        if read:
            self.sync_shadow()
        self._hook("after_substep")

    def step(self, action, substeps=None):
        count = self.substeps if substeps is None else _positive_steps(substeps)
        self.set_action(action)
        for _ in range(count):
            self._advance()
        self.tick += 1
        return self.data

    def _publish_rigid_transforms(self):
        import omni.physx

        self.simview.update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(False, True, True, False)

    def sync_render(self):
        self._hook("sync_render")
        self._publish_rigid_transforms()

    def close(self):
        self._hook("close")
        self._subscription = None
        self.sim.stop()
        self.sim.clear_instance()
