"""Translate a compiled MJCF model to native USD PhysX shapes and constraints."""

from collections import defaultdict

import mujoco
import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1))


def quat(r):
    return Gf.Quatf(*np.roll(r.as_quat(), 1).astype(float))


def vec(v):
    return Gf.Vec3f(*map(float, v))


def pose(obj, p, r):
    obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    obj.AddOrientOp().Set(quat(r))


def frame_joint(j, body, p, r, i):
    if body:
        getattr(j, f"CreateBody{i}Rel")().SetTargets([body])
    getattr(j, f"CreateLocalPos{i}Attr")(vec(p))
    getattr(j, f"CreateLocalRot{i}Attr")(quat(r))


def axis_rotation(a):
    return Rotation.align_vectors(np.array([a]), np.array([[1.0, 0.0, 0.0]]))[0]


class Author:
    def __init__(self, env):
        self.env, self.m, self.stage = env, env.model, env.stage
        m = self.m
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.neutral = d
        self.owner = np.zeros(m.nbody, dtype=int)
        self.center_of_mass = np.zeros((m.nbody, 3))
        self.paths = {0: "/World/MJCF/ground"}
        self.rigid = []
        self.joints, self.drives, self.shapes, self.shape_ids, self.constraints = {}, {}, {}, {}, {}
        self.mimics = set()
        self.force_rail_equalities = set()
        self.materials = {}
        self.shape_parts = {}
        self.static_shape_parents = {}
        self.conditioned_hulls = {}
        from .motors import ScalarMotors

        self.motors = ScalarMotors(m, explicit_position_hinges=getattr(env.adapter, "explicit_position_hinges", False))
        self.source_sleep_enabled = bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP))
        self.owners_of_root = defaultdict(list)
        self.anchored_bases = {}
        skip = getattr(env.adapter, "skip_body", None)
        self.skipped = set()
        for b in range(1, m.nbody):
            parent = int(m.body_parentid[b])
            if parent in self.skipped or (skip and skip(env, b)):
                self.skipped.add(b)
                continue
            if m.body_jntnum[b] or parent == 0:
                self.owner[b] = b
                self.owners_of_root[int(m.body_rootid[b])].append(b)
            else:
                self.owner[b] = self.owner[parent]
        self._bodies()
        self.explicit_owner_pairs = {
            tuple(sorted(self.owner[m.geom_bodyid[[g, h]]])) for g, h in zip(m.pair_geom1, m.pair_geom2)
        }
        self.filter_parent = not bool(m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) not in self.skipped:
                self._shape(g)
        if getattr(env, "aloha_pad_response", False):
            from ..rigid.materials import apply_priority_friction
            from ..rigid.pads import apply_pad_response

            apply_pad_response(self)
            apply_priority_friction(self)
        if getattr(env, "aloha_pad_response", False) or getattr(env.adapter, "preserve_finger_hulls", False):
            from ..rigid.finger_hulls import preserve_finger_hulls

            preserve_finger_hulls(self)
        if getattr(env, "instance", {}).get("simulator", {}).get("task_id") == "bed_bolt":
            from ..rigid.finger_hulls import _bisect, install_cells

            geom = int(m.geom("bolt::bolt_shank").id)
            mesh = UsdGeom.Mesh.Get(self.stage, self.shapes[geom])
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            radial_axis = int(np.argmin(np.ptp(points, axis=0)))
            install_cells(self, geom, _bisect(points, axis=radial_axis), suffix="boltShank", preserve_visual=True)
        author_colliders = getattr(env.adapter, "author_colliders", None)
        if author_colliders:
            author_colliders(self)
        self._joints()
        self._equalities()
        from .filters import LiveMaskFilters

        self.live_masks = LiveMaskFilters(self)
        self.filters()
        self.exclusions()
        self.live_masks.update()

    def _bodies(self):
        stage, d, m = self.stage, self.neutral, self.m
        UsdGeom.Xform.Define(stage, self.paths[0])
        for root, owners in self.owners_of_root.items():
            path = f"/World/MJCF/r{root}"
            prim = UsdGeom.Xform.Define(stage, path)
            articulate = len(owners) > 1 or (m.body_jntnum[root] and m.jnt_type[m.body_jntadr[root]] != 0)
            if articulate:
                UsdPhysics.ArticulationRootAPI.Apply(prim.GetPrim())
                a = PhysxSchema.PhysxArticulationAPI.Apply(prim.GetPrim())
                a.CreateEnabledSelfCollisionsAttr(True)
                if not self.source_sleep_enabled:
                    a.CreateSleepThresholdAttr(0.0)
                a.CreateSolverPositionIterationCountAttr(16)
                a.CreateSolverVelocityIterationCountAttr(4)
                if m.body_jntnum[root] and m.jnt_type[m.body_jntadr[root]] != 0:
                    # A reduced articulation's root link has no internal joint.
                    # Keep a world-fixed base so MJCF root hinges/slides/balls
                    # become actual, observable articulation DOFs.
                    base_path = path + "/static_base"
                    base = UsdGeom.Xform.Define(stage, base_path).GetPrim()
                    UsdPhysics.RigidBodyAPI.Apply(base)
                    mass = UsdPhysics.MassAPI.Apply(base)
                    mass.CreateMassAttr(1.0)
                    mass.CreateDiagonalInertiaAttr(vec([1.0] * 3))
                    fixed = UsdPhysics.FixedJoint.Define(stage, path + "/base_to_world")
                    fixed.CreateBody1Rel().SetTargets([base_path])
                    self.anchored_bases[root] = base_path
            for b in owners:
                bp = f"{path}/b{b}"
                self.paths[b] = bp
                obj = UsdGeom.Xform.Define(stage, bp)
                pose(obj, d.xpos[b], rotation(d.xquat[b]))
                if not articulate and not m.body_jntnum[b]:
                    continue
                self.rigid.append(b)
                prim = obj.GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(prim)
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                rb.CreateDisableGravityAttr(bool(m.body_gravcomp[b] >= 1.0))
                if not self.source_sleep_enabled:
                    rb.CreateSleepThresholdAttr(0.0)
                rb.CreateAngularDampingAttr(0)
                rb.CreateLinearDampingAttr(0)
                rb.CreateSolverPositionIterationCountAttr(16)
                rb.CreateSolverVelocityIterationCountAttr(4)
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
                members = np.flatnonzero(self.owner == b)
                mass = m.body_mass[members]
                rc = rotation(d.xquat[b])
                coms = rc.inv().apply(d.xipos[members] - d.xpos[b])
                total = float(mass.sum())
                cm = (mass @ coms) / total if total > 0 else np.zeros(3)
                self.center_of_mass[b] = cm
                tensor = np.zeros((3, 3))
                for bi, ell, local in zip(members, mass, coms):
                    rr = (rc.inv() * Rotation.from_matrix(d.ximat[bi].reshape(3, 3))).as_matrix()
                    dv = local - cm
                    tensor += rr @ np.diag(m.body_inertia[bi]) @ rr.T + ell * (np.eye(3) * (dv @ dv) - np.outer(dv, dv))
                eig, axes = np.linalg.eigh(tensor)
                if np.linalg.det(axes) < 0:
                    axes[:, 0] *= -1
                ma = UsdPhysics.MassAPI.Apply(prim)
                ma.CreateMassAttr(max(total, 1e-7))
                ma.CreateCenterOfMassAttr(vec(cm))
                ma.CreateDiagonalInertiaAttr(vec(np.maximum(eig, 1e-12)))
                ma.CreatePrincipalAxesAttr(quat(Rotation.from_matrix(axes)))
        for b in range(1, m.nbody):
            if b in self.skipped or b in self.paths:
                continue
            owner = int(self.owner[b])
            p, r = self.rel(owner, d.xpos[b], rotation(d.xquat[b]))
            self.paths[b] = f"{self.paths[owner]}/f{b}"
            pose(UsdGeom.Xform.Define(stage, self.paths[b]), p, r)

    def rel(self, b, p, r):
        if not b:
            return p, r
        inv = rotation(self.neutral.xquat[b]).inv()
        return inv.apply(p - self.neutral.xpos[b]), inv * r

    def body_weld_frames(self, eid, a, b, owner_a, owner_b):
        """Map the compiled MuJoCo weld anchors and relative rotation into PhysX link frames."""
        row = self.m.eq_data[eid]
        d = self.neutral
        ra, rb = rotation(d.xquat[a]), rotation(d.xquat[b])
        # mjEQ_WELD stores body2's local anchor before body1's. Their
        # orientations coincide when R_body1 * R_relative == R_body2.
        frame_a = self.rel(owner_a, d.xpos[a] + ra.apply(row[3:6]), ra * rotation(row[6:10]))
        frame_b = self.rel(owner_b, d.xpos[b] + rb.apply(row[:3]), rb)
        return frame_a, frame_b

    def _shape(self, g):
        m, d, st = self.m, self.neutral, self.stage
        b = int(m.geom_bodyid[g])
        o = int(self.owner[b])
        path = f"{self.paths[o]}/g{g}"
        kind = int(m.geom_type[g])
        mesh_scale = 1.0
        mesh_frame = None
        size = m.geom_size[g]
        if kind == 0:
            obj = UsdGeom.Plane.Define(st, path)
            obj.CreateWidthAttr(2 * size[0] if size[0] > 0 else 100.0)
            obj.CreateLengthAttr(2 * size[1] if size[1] > 0 else 100.0)
        elif kind == 2 or kind == 4:
            obj = UsdGeom.Sphere.Define(st, path)
            obj.CreateRadiusAttr(float(size[0]) if kind == 2 else 1.0)
        elif kind == 3 or kind == 5:
            obj = (UsdGeom.Capsule if kind == 3 else UsdGeom.Cylinder).Define(st, path)
            obj.CreateRadiusAttr(float(size[0]))
            obj.CreateHeightAttr(float(2 * size[1]))
            obj.CreateAxisAttr("Z")
        elif kind == 6:
            obj = UsdGeom.Cube.Define(st, path)
            obj.CreateSizeAttr(2.0)
        elif kind == 7:
            obj = UsdGeom.Mesh.Define(st, path)
            i = m.geom_dataid[g]
            a = m.mesh_vertadr[i]
            n = m.mesh_vertnum[i]
            faces = m.mesh_face[m.mesh_faceadr[i] : m.mesh_faceadr[i] + m.mesh_facenum[i]]
            verts = m.mesh_vert[a : a + n]
            collision = bool(m.geom_contype[g] or m.geom_conaffinity[g] or g in m.pair_geom1 or g in m.pair_geom2)
            if collision and m.mesh_graphadr[i] >= 0:
                # Compile-time source hulls can be capped to 64 or 128 robot vertices.
                # Their envelope can differ materially from the full visual mesh.
                hull = m.mesh_graph[m.mesh_graphadr[i] :]
                nv, nf = map(int, hull[:2])
                face_offset = 2 + 3 * nv + 3 * nf
                remap, index = np.unique(hull[face_offset : face_offset + 3 * nf], return_inverse=True)
                verts, faces = verts[remap], index.reshape(-1, 3)
            if collision and getattr(self.env, "register_compiler_mesh_frames", False):
                from .mesh_frames import collision_frame

                verts, mesh_frame = collision_frame(verts, m.mesh_quat[i])
            # PhysX cooks meshes in local units. Its absolute tolerances can erase
            # millimetre-scale holes and teeth. An inverse USD scale preserves
            # every world vertex while giving the cooker a well-scaled hull.
            if getattr(self.env, "condition_task_hulls", False) and "::" in (m.body(b).name or ""):
                if collision or (m.geom(g).name or "").startswith(("clock::", "bolt::")):
                    span = float(np.ptp(verts, axis=0).max())
                    if 0.0 < span < 0.1:
                        mesh_scale = 2.0 ** int(np.ceil(np.log2(0.5 / span)))
                        self.conditioned_hulls[g] = mesh_scale
            obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(verts * mesh_scale, dtype=np.float32)))
            obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
            obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(faces, dtype=np.int32).ravel()))
            obj.CreateSubdivisionSchemeAttr("none")
        else:
            raise ValueError(f"Unsupported MJCF geom type {kind} at geom {g}")
        p, r = self.rel(o, d.geom_xpos[g], Rotation.from_matrix(d.geom_xmat[g].reshape(3, 3)))
        pose(obj, p, r if mesh_frame is None else r * mesh_frame)
        if kind == 4 or kind == 6:
            obj.AddScaleOp().Set(vec(size))
        elif mesh_scale != 1.0:
            obj.AddScaleOp().Set(Gf.Vec3f(1.0 / mesh_scale))
        rgba = m.geom_rgba[g] if m.geom_matid[g] < 0 else m.mat_rgba[m.geom_matid[g]]
        obj.CreateDisplayColorAttr([vec(rgba[:3])])
        if rgba[3] > 0 and m.geom_group[g] != 3:
            obj.CreateDisplayOpacityAttr([float(rgba[3])])
        else:
            obj.GetVisibilityAttr().Set("invisible")
        if (
            not (m.geom_contype[g] or m.geom_conaffinity[g])
            and g not in m.pair_geom1
            and g not in m.pair_geom2
            and not (m.geom_group[g] == 3 and (m.geom(g).name or "").startswith(("clock::", "bolt::")))
        ):
            return
        if m.body_weldid[b] == 0 and o in self.rigid:
            # A fixed articulation root and all static scene geometry share
            # MuJoCo's world weld. PhysX unconditionally ignores an articulation
            # link's own parent, including pairs which MJCF allows for world
            # roots. Use a matching static collider, preserving the visual prim.
            if o not in self.static_shape_parents:
                parent = UsdGeom.Xform.Define(st, f"/World/MJCF/static_colliders/b{o}")
                pose(parent, d.xpos[o], rotation(d.xquat[o]))
                self.static_shape_parents[o] = str(parent.GetPath())
            physical = f"{self.static_shape_parents[o]}/g{g}"
            layer = st.GetEditTarget().GetLayer()
            if not Sdf.CopySpec(layer, Sdf.Path(path), layer, Sdf.Path(physical)):
                raise RuntimeError(f"Could not preserve static collider {path}")
            path = physical
            obj = UsdGeom.Gprim(st.GetPrimAtPath(path))
            obj.MakeInvisible()
        prim = obj.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        if kind == 7:
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(255)
        pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        pc.CreateContactOffsetAttr(max(0.00005, float(m.geom_margin[g])))
        pc.CreateRestOffsetAttr(0.0)
        mu = float(m.geom_friction[g, 0])
        if mu not in self.materials:
            mat = UsdShade.Material.Define(st, "/World/MJCF/materials/m" + str(len(self.materials)))
            a = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            a.CreateStaticFrictionAttr(mu)
            a.CreateDynamicFrictionAttr(mu)
            a.CreateRestitutionAttr(0.0)
            PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("max")
            self.materials[mu] = mat
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[mu], materialPurpose="physics")
        self.shapes[g] = path
        self.shape_ids[path] = g

    def _joints(self):
        m, d, st = self.m, self.neutral, self.stage
        self.joints_by_name = {}
        for b in self.rigid:
            count = int(m.body_jntnum[b])
            parent = int(self.owner[m.body_parentid[b]])
            base = f"/World/MJCF/r{m.body_rootid[b]}"
            parent_path = self.paths[parent] if parent in self.rigid else None
            if b in self.anchored_bases:
                parent_path = self.anchored_bases[b]
            if not count:
                p, r = d.xpos[b], rotation(d.xquat[b])
                j = UsdPhysics.FixedJoint.Define(st, f"{base}/j{b}")
                frame_joint(j, parent_path, *self.rel(parent if parent_path else 0, p, r), 0)
                frame_joint(j, self.paths[b], *self.rel(b, p, r), 1)
                continue
            if (
                count == 1
                and parent in self.rigid
                and m.body_weldid[parent]
                and (not self.filter_parent or tuple(sorted((parent, b))) in self.explicit_owner_pairs)
            ):
                # PhysX ignores collisionEnabled on directly connected articulation
                # links. A shape-free fixed intermediate link separates this source
                # pair, allowing the selected individual shapes to make contact.
                joint_parent = f"{base}/contact_parent_{b}"
                ghost = UsdGeom.Xform.Define(st, joint_parent)
                pose(ghost, d.xpos[parent], rotation(d.xquat[parent]))
                UsdPhysics.RigidBodyAPI.Apply(ghost.GetPrim())
                mass = UsdPhysics.MassAPI.Apply(ghost.GetPrim())
                mass.CreateMassAttr(1e-8)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-12))
                fixed = UsdPhysics.FixedJoint.Define(st, f"{base}/contact_fixed_{b}")
                fixed.CreateBody0Rel().SetTargets([parent_path])
                fixed.CreateBody1Rel().SetTargets([joint_parent])
                parent_path = joint_parent
            for k in range(count):
                i = int(m.body_jntadr[b]) + k
                kind = int(m.jnt_type[i])
                if kind == 0:
                    continue
                last = k == count - 1
                child_path = self.paths[b] if last else f"{base}/virtual_{b}_{k}"
                if not last:
                    # An MJCF body may own several ordered scalar DOFs. PhysX represents these
                    # with a serial chain, placing the actual body's inertia on its final link.
                    ghost = UsdGeom.Xform.Define(st, child_path)
                    pose(ghost, d.xpos[b], rotation(d.xquat[b]))
                    UsdPhysics.RigidBodyAPI.Apply(ghost.GetPrim())
                    mm = UsdPhysics.MassAPI.Apply(ghost.GetPrim())
                    mm.CreateMassAttr(1e-8)
                    mm.CreateDiagonalInertiaAttr(vec([1e-12] * 3))
                    PhysxSchema.PhysxRigidBodyAPI.Apply(ghost.GetPrim()).CreateDisableGravityAttr(True)
                stem = f"j{b}" if count == 1 else f"u{i}"
                self.joints_by_name[stem] = i
                path = f"{base}/{stem}"
                rr = rotation(d.xquat[b])
                p = d.xpos[b] + rr.apply(m.jnt_pos[i])
                r = rr * axis_rotation(m.jnt_axis[i])
                if kind == 1:
                    j = UsdPhysics.SphericalJoint.Define(st, path)
                    j.CreateAxisAttr("X")
                    if m.jnt_limited[i]:
                        cone = float(np.degrees(m.jnt_range[i, 1]))
                        if 0 < cone < 180:
                            j.CreateConeAngle0LimitAttr(cone)
                            j.CreateConeAngle1LimitAttr(cone)
                else:
                    j = (UsdPhysics.RevoluteJoint if kind == 3 else UsdPhysics.PrismaticJoint).Define(st, path)
                    j.CreateAxisAttr("X")
                    conv = 180 / np.pi if kind == 3 else 1.0
                    q0 = m.qpos0[m.jnt_qposadr[i]]
                    if m.jnt_limited[i]:
                        j.CreateLowerLimitAttr(float((m.jnt_range[i, 0] - q0) * conv))
                        j.CreateUpperLimitAttr(float((m.jnt_range[i, 1] - q0) * conv))
                    elif kind == 3:
                        # USD selects PhysX's unwrapped revolute implementation only
                        # for a joint with limits. These bounds exceed 2,770 turns
                        # in each direction and keep multi-turn screws observable.
                        j.CreateLowerLimitAttr(-1e6)
                        j.CreateUpperLimitAttr(1e6)
                    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular" if kind == 3 else "linear")
                    kp, kv, force = self.motors.stiffness[i], self.motors.damping[i], self.motors.max_force[i]
                    drive.CreateTypeAttr("force")
                    drive.CreateStiffnessAttr(kp / conv)
                    drive.CreateDampingAttr(kv / conv)
                    if np.isfinite(force):
                        drive.CreateMaxForceAttr(force)
                    target = drive.CreateTargetPositionAttr(float((m.qpos_spring[m.jnt_qposadr[i]] - q0) * conv))
                    self.drives[i] = (target, conv, q0)
                self.joints[i] = j
                parent_frame = parent if k == 0 else b
                frame_joint(j, parent_path, *self.rel(parent_frame if parent_path else 0, p, r), 0)
                frame_joint(j, child_path, *self.rel(b, p, r), 1)
                parent_path = child_path

    def _equalities(self):
        m, d, st = self.m, self.neutral, self.stage
        from .grasp import add_sensors

        self.sensors = add_sensors(self)
        for i in range(m.neq):
            typ = int(m.eq_type[i])
            a, b = map(int, (m.eq_obj1id[i], m.eq_obj2id[i]))
            if (
                typ == 2
                and a in self.joints
                and b in self.joints
                and m.eq_active0[i]
                and m.jnt_type[a] == m.jnt_type[b]
                and int(m.jnt_type[a]) in (2, 3)
                and m.body_rootid[m.jnt_bodyid[a]] == m.body_rootid[m.jnt_bodyid[b]]
                and m.eq_data[i, 1] != 0
                and np.allclose(m.eq_data[i, 2:5], 0)
            ):
                # PhysX accepts rotX, rotY, rotZ even on a one-DOF prismatic
                # joint. A transX instance is ignored by the articulation parser.
                mimic = PhysxSchema.PhysxMimicJointAPI.Apply(self.joints[a].GetPrim(), "rotX")
                mimic.CreateReferenceJointRel().SetTargets([self.joints[b].GetPath()])
                mimic.CreateReferenceJointAxisAttr("rotX")
                mimic.CreateGearingAttr(-float(m.eq_data[i, 1]))
                if getattr(self.env, "aloha_pad_response", False):
                    from ..rigid.pads import apply_rail_response

                    apply_rail_response(self, i, a, b, mimic)
                mimic.CreateOffsetAttr(-float(m.eq_data[i, 0]))
                self.mimics.add(i)
                continue
            if typ not in (0, 1):
                continue
            if a < 0 or b < 0:
                continue
            site_pair = int(m.eq_objtype[i]) == int(mujoco.mjtObj.mjOBJ_SITE)
            if site_pair:
                sa, sb = a, b
                a, b = int(m.site_bodyid[sa]), int(m.site_bodyid[sb])
            if a in self.skipped or b in self.skipped:
                continue
            ao, bo = int(self.owner[a]), int(self.owner[b])
            if ao == bo:
                continue
            ap, bp = self.paths[ao] if ao in self.rigid else None, self.paths[bo] if bo in self.rigid else None
            if i in self.sensors:
                ao, ap, _ = self.sensors[i]
            if not (ap or bp):
                continue
            path = "/World/MJCF/E/e" + str(i)
            j = (UsdPhysics.FixedJoint if typ == 1 else UsdPhysics.SphericalJoint).Define(st, path)
            if typ == 1 and not site_pair:
                frames = self.body_weld_frames(i, a, b, ao if ap else 0, bo if bp else 0)
            elif site_pair:
                p, pb = d.site_xpos[sa], d.site_xpos[sb]
                r = Rotation.from_matrix(d.site_xmat[sa].reshape(3, 3))
                rb = Rotation.from_matrix(d.site_xmat[sb].reshape(3, 3))
                frames = self.rel(ao if ap else 0, p, r), self.rel(bo if bp else 0, pb, rb)
            else:
                r = rotation(d.xquat[a])
                p = d.xpos[a] + r.apply(m.eq_data[i, :3])
                pb = d.xpos[b] + rotation(d.xquat[b]).apply(m.eq_data[i, 3:6])
                frames = self.rel(ao if ap else 0, p, r), self.rel(bo if bp else 0, pb, r)
            frame_joint(j, ap, *frames[0], 0)
            frame_joint(j, bp, *frames[1], 1)
            j.CreateExcludeFromArticulationAttr(True)
            j.CreateCollisionEnabledAttr(True)
            j.CreateJointEnabledAttr(bool(m.eq_active0[i]))
            self.constraints[i] = (j, ao if ap else 0, bo if bp else 0, a, b)

    def collider_paths(self, geometry_id):
        return self.shape_parts.get(geometry_id, (self.shapes[geometry_id],))

    def filters(self):
        m, st = self.m, self.stage
        masks = defaultdict(list)
        unique = set(m.pair_geom1.tolist() + m.pair_geom2.tolist())
        for g, path in self.shapes.items():
            ct, ca = self.live_masks.ceiling[g]
            masks[(int(ct), int(ca), g if g in unique else -1)].extend(self.collider_paths(g))
        root = "/World/MJCF/groups"
        pairs = {tuple(sorted(x)) for x in zip(m.pair_geom1, m.pair_geom2)}
        groups = {}
        for k, paths in masks.items():
            group = UsdPhysics.CollisionGroup.Define(st, root + "/g" + str(len(groups)))
            groups[k] = group
            group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(paths)
        for i, (ka, ga) in enumerate(groups.items()):
            blocked = []
            for kb, gb in list(groups.items())[i:]:
                if not (ka[0] & kb[1] or kb[0] & ka[1]) and tuple(sorted((ka[2], kb[2]))) not in pairs:
                    blocked.append(gb.GetPath())
            if blocked:
                ga.CreateFilteredGroupsRel().SetTargets(blocked)

    def exclusions(self):
        m = self.m
        pairs = {tuple(sorted((int(a), int(b)))) for a, b in zip(m.pair_geom1, m.pair_geom2)}
        excluded = set((int(sig) >> 16, int(sig) & 65535) for sig in m.exclude_signature)
        by_body = defaultdict(list)
        for g in self.shapes:
            by_body[int(m.geom_bodyid[g])].append(g)
        blocked = defaultdict(set)
        from .filters import filter_welded_neighbors

        filter_welded_neighbors(self, pairs, blocked)
        for a, b in excluded:
            for g in by_body[a]:
                for h in by_body[b]:
                    if tuple(sorted((g, h))) not in pairs:
                        blocked[g].update(self.collider_paths(h))
        for g, others in blocked.items():
            for path in self.collider_paths(g):
                api = UsdPhysics.FilteredPairsAPI.Apply(self.stage.GetPrimAtPath(path))
                api.CreateFilteredPairsRel().SetTargets(sorted(others))
