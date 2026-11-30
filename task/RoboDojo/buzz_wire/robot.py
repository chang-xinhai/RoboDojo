"""Franka with the actual Robotiq 2F-85 linkage from a frozen RoboARC instance.

The MJCF compiler is used for asset decoding and stateless kinematics only.
PhysX owns the articulation, contact constraints, clock and all measured state.
"""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

ROOT = "/World/Robot"
ARM = [f"joint{i}" for i in range(1, 8)]
FINGERS = ["finger_joint1", "finger_joint2"]
TCP_OFFSET = np.array([0.0, 0.0, 0.1029])


def _compile(instance_dir, roboarc_root):
    scene = Path(instance_dir) / "instance_assets/mujoco"
    root = ET.parse(scene / "scene.xml").getroot()
    world = root.find("worldbody")
    for body in list(world):
        if body.get("name") != "robot":
            world.remove(body)
    used_mesh = {g.get("mesh") for g in world.iter("geom")}
    assets = Path(roboarc_root) / "source/assets"
    for mesh in root.findall("asset/mesh"):
        if mesh.get("name") not in used_mesh:
            root.find("asset").remove(mesh)
        else:
            filename = (
                mesh.get("file")
                .replace("@genesis-assets@/xml/franka_emika_panda/", "robots/franka_emika_panda/")
                .removeprefix("@robot-assets@/")
            )
            mesh.set("file", str((assets / filename).resolve()))
    for eq in root.findall("equality/weld"):
        root.find("equality").remove(eq)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _rot(q):
    return Rot.from_quat(np.roll(q, -1))


def _wxyz(rotation):
    return np.roll(rotation.as_quat(), 1)


class FrozenRobot:
    def __init__(self, stage, instance_dir, roboarc_root):
        self.stage = stage
        self.model = model = _compile(instance_dir, roboarc_root)
        self.data = data = mujoco.MjData(model)
        self.home = np.array(json.loads((Path(instance_dir) / "instance.json").read_text())["reset_joint_targets"])
        self.meta = json.loads((Path(instance_dir) / "instance_assets/mujoco/scene.json").read_text())
        self.ids = np.array([model.joint(n).id for n in ARM + FINGERS])
        self.hand = model.body("hand").id
        self.jaw_paths = {s: f"{ROOT}/{s}_finger" for s in ("left", "right")}
        self.roles = {}
        self.static_shape_sources = {}
        self._coll = []
        self._guard_points = []
        self.safety_events = {}
        inst = json.loads((Path(instance_dir) / "instance.json").read_text())
        self.control_dt = 1.0 / inst["control_hz"]
        self.floor = float(model.body_pos[model.body("robot").id, 2] - 0.015)
        self.speeds = np.array([2.175] * 4 + [2.61] * 3)
        self.torque_caps = np.array([50.0] * 4 + [12.0] * 3)
        self.passive_joints = [
            (model.jnt_qposadr[model.joint(f"r85_{side}_{part}_joint").id], sign)
            for side in ("left", "right")
            for part, sign in (("spring_link", 1), ("coupler", -1), ("follower", -1))
        ]

        mujoco.mj_forward(model, data)
        # Massless fixed reference frames follow their closest massive parent.
        self.owner = {}
        self.paths = {}
        for i in range(1, model.nbody):
            name = model.body(i).name
            if name == "robot":
                continue
            owner = i if model.body_mass[i] > 0 else self.owner[model.body_parentid[i]]
            self.owner[i] = owner
            self.paths[i] = f"{ROOT}/{model.body(owner).name}" + (f"/{name}" if i != owner else "")
        self.hand_path = self.paths[self.hand]
        self.grasp_body_path = self.paths[self.owner[self.hand]]
        self.hand_local_pos, self.hand_local_rot = self.relative(self.owner[self.hand], self.hand)
        self._author()

    def relative(self, parent, child, local=(0, 0, 0), orientation=None):
        data = self.data
        qp, qc = _rot(data.xquat[parent]), _rot(data.xquat[child])
        xyz = qp.inv().apply(data.xpos[child] + qc.apply(local) - data.xpos[parent])
        return xyz, qp.inv() * qc * (orientation if orientation is not None else Rot.identity())

    def _author(self):
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

        m, d, stage = self.model, self.data, self.stage

        def vec(v):
            return Gf.Vec3f(*map(float, v))

        def quat(rotation):
            q = _wxyz(rotation)
            return Gf.Quatf(float(q[0]), vec(q[1:]))

        def xform(obj, p, r):
            obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
            obj.AddOrientOp().Set(quat(r))

        def joint_frames(joint, parent, child, p0, r0, p1, r1):
            if parent is not None:
                joint.CreateBody0Rel().SetTargets([self.paths[parent]])
            joint.CreateBody1Rel().SetTargets([self.paths[child]])
            joint.CreateLocalPos0Attr(vec(p0))
            joint.CreateLocalRot0Attr(quat(r0))
            joint.CreateLocalPos1Attr(vec(p1))
            joint.CreateLocalRot1Attr(quat(r1))

        def drive(prim, stiffness, damping, limit=None, target=None):
            api = UsdPhysics.DriveAPI.Apply(prim, "angular")
            # USD angular PD gains are per degree here; PhysX tensors expose SI/rad.
            api.CreateTypeAttr("force")
            api.CreateStiffnessAttr(float(np.deg2rad(stiffness)))
            api.CreateDampingAttr(float(np.deg2rad(damping)))
            if limit is not None:
                api.CreateMaxForceAttr(float(limit))
            if target is not None:
                api.CreateTargetPositionAttr(float(np.rad2deg(target)))

        top = UsdGeom.Xform.Define(stage, ROOT)
        UsdPhysics.ArticulationRootAPI.Apply(top.GetPrim())
        art = PhysxSchema.PhysxArticulationAPI.Apply(top.GetPrim())
        art.CreateEnabledSelfCollisionsAttr(True)
        art.CreateSolverPositionIterationCountAttr(32)
        art.CreateSolverVelocityIterationCountAttr(8)
        self.roles[ROOT] = "robot"
        table = {a["joint"]: a for a in self.meta["robot"]["actuators"]}
        for i, path in self.paths.items():
            obj = UsdGeom.Xform.Define(stage, path)
            body = obj.GetPrim()
            owner = self.owner[i]
            if owner != i:
                xform(obj, *self.relative(owner, i))
                continue
            xform(obj, d.xpos[i], _rot(d.xquat[i]))
            UsdPhysics.RigidBodyAPI.Apply(body)
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
            rb.CreateDisableGravityAttr(True)
            rb.CreateLinearDampingAttr(0)
            rb.CreateAngularDampingAttr(0)
            report = PhysxSchema.PhysxContactReportAPI.Apply(body)
            report.CreateThresholdAttr(0)
            mass = UsdPhysics.MassAPI.Apply(body)
            mass.CreateMassAttr(float(m.body_mass[i]))
            mass.CreateCenterOfMassAttr(vec(m.body_ipos[i]))
            mass.CreateDiagonalInertiaAttr(vec(m.body_inertia[i]))
            mass.CreatePrincipalAxesAttr(quat(_rot(m.body_iquat[i])))
            self.roles[path] = "robot"

            par = self.owner.get(int(m.body_parentid[i]))
            nj = m.body_jntnum[i]
            if nj > 1:
                raise ValueError("multiple joints on a single robot body")
            if nj:
                j = int(m.body_jntadr[i])
                name = m.joint(j).name
                joint = UsdPhysics.RevoluteJoint.Define(stage, f"{ROOT}/joints/{name}")
                axis = m.jnt_axis[j]
                axial = ["X", "Y", "Z"][int(np.argmax(axis))]
                if not np.allclose(axis, np.eye(3)["XYZ".index(axial)]):
                    raise ValueError(f"unexpected axis for {name}: {axis}")
                joint.CreateAxisAttr(axial)
                joint.CreateLowerLimitAttr(float(np.rad2deg(m.jnt_range[j, 0])))
                joint.CreateUpperLimitAttr(float(np.rad2deg(m.jnt_range[j, 1])))
                p0, r0 = self.relative(par, i, m.jnt_pos[j])
                joint_frames(joint, par, i, p0, r0, m.jnt_pos[j], Rot.identity())
                api = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
                api.CreateArmatureAttr(float(m.dof_armature[m.jnt_dofadr[j]]))
                if name in table:
                    a = table[name]
                    limit = min(a["force"], self.torque_caps[ARM.index(name)]) if name in ARM else a["force"]
                    drive(joint.GetPrim(), a["kp"], a["kv"], limit)
                else:
                    k = m.jnt_stiffness[j]
                    # Source restores springref=2.62 after loading all frozen Panda scenes.
                    target = 2.62 if "spring_link" in name else m.qpos_spring[m.jnt_qposadr[j]]
                    drive(joint.GetPrim(), k, m.dof_damping[m.jnt_dofadr[j]], target=target)
            else:
                joint = UsdPhysics.FixedJoint.Define(stage, f"{ROOT}/joints/fix_{m.body(i).name}")
                p0, r0 = self.relative(par or 0, i)
                joint_frames(joint, par, i, p0, r0, (0, 0, 0), Rot.identity())
        for eq in range(m.neq):
            one, two = int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])
            if m.eq_type[eq] == mujoco.mjtEq.mjEQ_CONNECT:
                joint = UsdPhysics.SphericalJoint.Define(stage, f"{ROOT}/joints/closure_{eq}")
                joint_frames(joint, one, two, m.eq_data[eq, :3], Rot.identity(), m.eq_data[eq, 3:6], Rot.identity())
                joint.CreateExcludeFromArticulationAttr(True)
            elif m.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT:
                path = f"{ROOT}/joints/{m.joint(one).name}"
                coupling = PhysxSchema.PhysxMimicJointAPI.Apply(stage.GetPrimAtPath(path), "rotX")
                coupling.CreateReferenceJointRel().SetTargets([f"{ROOT}/joints/{m.joint(two).name}"])
                coupling.CreateReferenceJointAxisAttr("rotX")
                coupling.CreateGearingAttr(-1.0)

        # MuJoCo also filters rigidly welded groups and adjacent movable groups.
        # A fixed pad is its follower for this rule, even though it has its own
        # PhysX rigid body so the two tactile sensors can resolve contact frames.
        massive = [i for i, owner in self.owner.items() if i == owner]
        for j, a in enumerate(massive):
            wa = int(m.body_weldid[a])
            for b in massive[j + 1 :]:
                wb = int(m.body_weldid[b])
                pa = int(m.body_weldid[m.body_parentid[wa]])
                pb = int(m.body_weldid[m.body_parentid[wb]])
                if wa == wb or (wa and wb and (wa == pb or wb == pa)):
                    api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(self.paths[a]))
                    api.CreateFilteredPairsRel().AddTarget(self.paths[b])

        # Explicit source exclusions include the coupler/follower on each closed loop.
        for sig in m.exclude_signature:
            a, b = int(sig) >> 16, int(sig) & 0xFFFF
            if a in self.owner and b in self.owner:
                api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(self.paths[self.owner[a]]))
                api.CreateFilteredPairsRel().AddTarget(self.paths[self.owner[b]])

        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            owner = self.owner[b]
            base = self.paths[b]
            path = f"{base}/geom_{g}"
            collision = bool(m.geom_contype[g] or m.geom_conaffinity[g])
            shape_rotation = _rot(m.geom_quat[g])
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(m.geom_dataid[g])
                verts = m.mesh_vert[m.mesh_vertadr[mesh] :][: m.mesh_vertnum[mesh]]
                faces = m.mesh_face[m.mesh_faceadr[mesh] :][: m.mesh_facenum[mesh]]
                if collision and m.mesh_graphadr[mesh] >= 0:
                    # MuJoCo stores its cooked convex envelope in the mesh graph.
                    # In particular the Robotiq hulls were reduced to 128 vertices.
                    graph = m.mesh_graph[m.mesh_graphadr[mesh] :]
                    nv, nf = map(int, graph[:2])
                    offset = 2 + 3 * nv + 3 * nf
                    unique, index = np.unique(graph[offset : offset + 3 * nf], return_inverse=True)
                    verts, faces = verts[unique], index.reshape(-1, 3)
                if collision and mujoco.mj_versionString() == "3.14.0":
                    from ..roboarc_lite.core.mesh_frames import collision_frame

                    verts, mesh_frame = collision_frame(verts, m.mesh_quat[mesh])
                    if mesh_frame is not None:
                        shape_rotation = shape_rotation * mesh_frame
                geom = UsdGeom.Mesh.Define(stage, path)
                geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(verts, dtype=np.float32)))
                geom.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
                geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
                geom.CreateSubdivisionSchemeAttr("none")
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                geom = UsdGeom.Cube.Define(stage, path)
                geom.CreateSizeAttr(2)
                verts = np.array(np.meshgrid(*[[-v, v] for v in m.geom_size[g]])).reshape(3, -1).T
            else:
                raise ValueError(f"unhandled robot geom {m.geom_type[g]}")
            xform(geom, m.geom_pos[g], shape_rotation)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                geom.AddScaleOp().Set(vec(m.geom_size[g]))
            mid = m.geom_matid[g]
            color = m.mat_rgba[mid] if mid >= 0 else m.geom_rgba[g]
            geom.CreateDisplayColorAttr([vec(color[:3])])
            if not collision:
                # RTX does not consistently use primvars:displayColor as a surface.
                # A bound PreviewSurface also preserves dark linkage parts in RGB.
                key = "_".join(str(round(float(c) * 10000)) for c in color[:3])
                path_mat = f"{ROOT}/materials/rgb_{key}"
                mat = UsdShade.Material.Get(stage, path_mat)
                if not mat:
                    mat = UsdShade.Material.Define(stage, path_mat)
                    shader = UsdShade.Shader.Define(stage, path_mat + "/Preview")
                    shader.CreateIdAttr("UsdPreviewSurface")
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(vec(color[:3]))
                    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.52)
                    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
            if collision:
                geom.CreateVisibilityAttr("invisible")
                prim = geom.GetPrim()
                if m.body_weldid[b] == 0:
                    # World-welded Panda shapes must collide with the first
                    # moving link and avoid contacts with other static shapes.
                    parent_path = f"/World/StaticRobot/{m.body(b).name}"
                    if not stage.GetPrimAtPath(parent_path):
                        parent = UsdGeom.Xform.Define(stage, parent_path)
                        xform(parent, d.xpos[b], _rot(d.xquat[b]))
                    physical = f"{parent_path}/geom_{g}"
                    layer = stage.GetEditTarget().GetLayer()
                    if not Sdf.CopySpec(layer, Sdf.Path(path), layer, Sdf.Path(physical)):
                        raise RuntimeError(f"Could not preserve fixed Panda collider {path}")
                    self.static_shape_sources[physical] = path
                    self.roles[path] = "robot"
                    path = physical
                    prim = stage.GetPrimAtPath(path)
                UsdPhysics.CollisionAPI.Apply(prim)
                c = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                c.CreateContactOffsetAttr(0.00005)
                c.CreateRestOffsetAttr(0.0)
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                    # Use the MJCF compiler's maxhullvert on gripper linkage hulls.
                    if m.body(b).name.startswith("r85"):
                        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(128)
                mu = float(m.geom_friction[g, 0])
                mat = UsdShade.Material.Define(stage, f"{ROOT}/materials/mu_{round(mu * 10000)}")
                ma = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                ma.CreateStaticFrictionAttr(mu)
                ma.CreateDynamicFrictionAttr(mu)
                ma.CreateRestitutionAttr(0)
                combine = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
                if mu == 0.0:  # MJCF priority-1 frictionless spring links and drivers.
                    combine.CreateFrictionCombineModeAttr("min")
                elif m.body(b).name in ("left_finger", "right_finger"):
                    # The handle's coefficient is .3. MuJoCo uses max(.6/.7, .3).
                    combine.CreateFrictionCombineModeAttr("max")
                    # Original fingertip/handle contacts are compliant. At the
                    # reference pickup, 52 MuJoCo contact samples (steps 340–352)
                    # gave 5.56 kN/m median F_normal/depth and 7.39 kN/m for
                    # the least-squares slope. Fit the shared 2F-85 pad near the
                    # middle of that range, with critical damping at wand mass.
                    stiffness = 6400.0
                    combine.CreateCompliantContactStiffnessAttr(stiffness)
                    combine.CreateCompliantContactDampingAttr(15.0)
                    combine.CreateCompliantContactAccelerationSpringAttr(False)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
                self.roles[path] = "robot"
                if m.body(b).name not in {f"link{k}" for k in range(8)}:
                    self._guard_points.append((b, _rot(m.geom_quat[g]).apply(verts) + m.geom_pos[g]))
                local, rotation = self.relative(owner, b, m.geom_pos[g], _rot(m.geom_quat[g]))
                # MuJoCo's source grader uses local geom AABBs rotated to world.
                center, half = np.asarray(m.geom_aabb[g]).reshape(2, 3)
                self._coll.append((owner, local + rotation.apply(center), rotation, half, path))

    def initialize(self):
        import omni.physics.tensors as tensors
        from pxr import UsdUtils

        stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        self.simview = tensors.create_simulation_view("numpy", stage_id=stage_id)
        self.view = self.simview.create_articulation_view(ROOT)
        if self.view.count != 1:
            raise RuntimeError(f"expected one PhysX articulation at {ROOT}, got {self.view.count}")
        self.batch = np.array([0], dtype=np.int32)
        meta = self.view.shared_metatype
        # Native passive viscous damping acts independently of the capped PD motor.
        # Tensor articulation units are SI. Applying it as a second drive would
        # incorrectly subject damping to the motor's 0.30 N·m force cap.
        friction = self.view.get_dof_friction_properties().copy()
        for j, name in enumerate(meta.dof_names):
            if name in ARM + FINGERS:
                joint = self.model.joint(name).id
                friction[0, j, 2] = self.model.dof_damping[self.model.jnt_dofadr[joint]]
        self.view.set_dof_friction_properties(friction, self.batch)
        self.dofs = [meta.dof_names.index(n) for n in ARM + FINGERS]
        self.motor_kp = self.view.get_dof_stiffnesses()[0, self.dofs].astype(float)
        self.motor_kd = self.view.get_dof_dampings()[0, self.dofs].astype(float)
        self.motor_caps = self.view.get_dof_max_forces()[0, self.dofs].astype(float)
        self.link_idx = {i: meta.link_names.index(self.model.body(i).name) for i in self.owner if self.owner[i] == i}
        self._aabb_link_indices = [self.link_idx[v[0]] for v in self._coll]
        self._aabb_centers = np.stack([v[1] for v in self._coll])
        self._aabb_axes = np.stack([v[2].as_matrix() for v in self._coll])
        self._aabb_half = np.stack([v[3] for v in self._coll])
        x = np.zeros((1, self.view.max_dofs), dtype=np.float32)
        x[0, self.dofs] = np.r_[self.home, self.home[-1]]
        self.view.set_dof_positions(x, self.batch)
        self.view.set_dof_velocities(np.zeros_like(x), self.batch)
        self._targets = x.copy()
        for name in ("r85_left_spring_link_joint", "r85_right_spring_link_joint"):
            self._targets[0, meta.dof_names.index(name)] = 2.62
        self.view.set_dof_position_targets(self._targets, self.batch)
        self._last_action = self.home.copy()
        self.sample_motor_efforts()

    def _lowest_gripper(self, q, grip):
        d, m = self.data, self.model
        d.qpos[m.jnt_qposadr[self.ids]] = np.r_[q, grip, grip]
        for index, sign in self.passive_joints:
            d.qpos[index] = sign * grip
        mujoco.mj_kinematics(m, d)
        return min(
            float((points @ d.xmat[b].reshape(3, 3)[2]).min() + d.xpos[b, 2]) for b, points in self._guard_points
        )

    @staticmethod
    def _pose_delta(first, second):
        return np.array([np.linalg.norm(second[0] - first[0]), (_rot(first[1]).inv() * _rot(second[1])).magnitude()])

    def _guard_target(self, a):
        # Mirror the published 40 Hz Panda speed/lead and gripper/table guards.
        prev = self._last_action[:7]
        step = a[:7] - prev
        self.safety_events = {}
        if not np.any(step):
            return a

        def record(name, fraction):
            if fraction < 1:
                self.safety_events[name] = float(fraction)
            return fraction

        cap = self.speeds * self.control_dt
        if np.any(np.abs(step) > cap + 1e-6):
            amp = np.maximum(np.abs(step), 1e-12)
            step *= record("joint_speed", (cap / amp).min())
        old_pose = self.fk(prev)
        limits = np.array([1.7, 2.5])
        for _ in range(4):
            ratio = (self._pose_delta(old_pose, self.fk(prev + step)) / (limits * self.control_dt)).max()
            if ratio <= 1.0001:
                break
            step *= record("tcp_speed", 1 / ratio)
        measured = self.positions()[:7]
        gap = prev - measured
        kp = np.array([v["kp"] for v in self.meta["robot"]["actuators"][:7]])
        room = np.maximum(self.torque_caps / kp + self.speeds * (0.1 + self.control_dt), np.abs(gap))
        mask = np.abs(gap + step) > room + 1e-6
        if mask.any():
            reach = (room[mask] - np.sign(step[mask]) * gap[mask]) / np.abs(step[mask])
            step *= record("joint_lead", np.clip(reach.min(), 0, 1))
        measured_pose = self.fk(measured)
        room_tcp = np.maximum(self._pose_delta(measured_pose, old_pose), limits * (0.1 + self.control_dt / 2))
        if np.any(self._pose_delta(measured_pose, self.fk(prev + step)) > room_tcp * 1.0001):
            lo, hi = 0.0, 1.0
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                if np.all(self._pose_delta(measured_pose, self.fk(prev + step * mid)) <= room_tcp):
                    lo = mid
                else:
                    hi = mid
            step *= record("tcp_lead", lo)
        z = self._lowest_gripper(prev + step, a[-1])
        if z < self.floor - 1e-5:
            bound = min(self.floor, self._lowest_gripper(prev, a[-1]))
            if z < bound - 1e-5:
                lo, hi = 0.0, 1.0
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    if self._lowest_gripper(prev + step * mid, a[-1]) >= bound + 1e-6:
                        lo = mid
                    else:
                        hi = mid
                step *= record("table_floor", lo)
        a[:7] = prev + step
        return a.astype(np.float32).astype(float)

    def set_action(self, action, static_stop=False):
        a = np.asarray(action, dtype=float)
        if a.shape != (8,) or not np.isfinite(a).all():
            raise ValueError("expected eight finite joint targets")
        a = np.clip(a, self.model.jnt_range[self.ids[:8], 0], self.model.jnt_range[self.ids[:8], 1])
        a = self._guard_target(a)
        if static_stop:
            a[:7] = self.positions()[:7]
            self.safety_events["static_stop"] = True
        self._targets[0, self.dofs] = np.r_[a, a[-1]]
        self.view.set_dof_position_targets(self._targets, self.batch)
        self._last_action = a.copy()

    def _compact(self, values):
        raw = np.asarray(values)[0, self.dofs].astype(float)
        return raw[:8]

    def positions(self):
        return self._compact(self.view.get_dof_positions())

    def velocities(self):
        return self._compact(self.view.get_dof_velocities())

    def sample_motor_efforts(self):
        """Reconstruct the source law at the start of the next PhysX integration substep."""
        q = self.view.get_dof_positions()[0, self.dofs].astype(float)
        v = self.view.get_dof_velocities()[0, self.dofs].astype(float)
        target = self.view.get_dof_position_targets()[0, self.dofs].astype(float)
        speed = self.view.get_dof_velocity_targets()[0, self.dofs].astype(float)
        self._sampled_motor = np.clip(
            self.motor_kp * (target - q) + self.motor_kd * (speed - v), -self.motor_caps, self.motor_caps
        )

    def efforts(self, individual=False):
        """Return the preceding benchmark tick's final loaded substep, or the initialized birth sample."""
        motor = self._sampled_motor
        return motor.copy() if individual else np.r_[motor[:7], motor[7:].sum()]

    def projected_reactions(self):
        """PhysX projected joint reactions, including constrained and passive loads."""
        raw = np.asarray(self.view.get_dof_projected_joint_forces())[0, self.dofs]
        return np.r_[raw[:7], raw[7:].sum()].astype(float)

    def _links(self):
        return np.asarray(self.view.get_link_transforms())[0]

    def tcp_pose(self):
        t = self._links()[self.link_idx[self.owner[self.hand]]]
        rot = Rot.from_quat(t[3:])
        p = t[:3] + rot.apply(self.hand_local_pos + self.hand_local_rot.apply(TCP_OFFSET))
        return p, _wxyz(rot * self.hand_local_rot)

    def fk(self, q):
        """Stateless forward kinematics in the original hand TCP frame."""
        self.data.qpos[self.model.jnt_qposadr[self.ids[:7]]] = q
        mujoco.mj_kinematics(self.model, self.data)
        r = _rot(self.data.xquat[self.hand])
        return self.data.xpos[self.hand] + r.apply(TCP_OFFSET), _wxyz(r)

    def ik(self, pos, quat, seed=None):
        """Solve for the hand TCP, with a bounded retry when a supplied posture stalls."""
        pos, rot = np.asarray(pos, dtype=float), _rot(quat)
        q = self.positions()[:7] if seed is None else np.asarray(seed, dtype=float)[:7].copy()
        limits = self.model.jnt_range[self.ids[:7]]
        q = np.clip(q, limits[:, 0], limits[:, 1])
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros_like(jac_pos)
        for _ in range(65):
            p, wxyz = self.fk(q)
            err = np.r_[pos - p, (rot * _rot(wxyz).inv()).as_rotvec()]
            if np.linalg.norm(err[:3]) < 2e-5 and np.linalg.norm(err[3:]) < 2e-4:
                return q
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jac(self.model, self.data, jac_pos, jac_rot, p, self.hand)
            J = np.vstack((jac_pos, jac_rot))[:, self.model.jnt_dofadr[self.ids[:7]]]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err)
            q = np.clip(q + dq * min(1, 0.18 / max(np.abs(dq).max(), 1e-12)), limits[:, 0], limits[:, 1])
        if seed is None:
            return q

        # Componentwise clipping can stall at a joint stop. Retry from the
        # measured configuration with the limits inside the optimization.
        # A small posture cost selects a nearby solution in redundant poses.
        measured = self.positions()[:7]

        def residual(joints):
            position, orientation = self.fk(joints)
            return np.r_[position - pos, (rot * _rot(orientation).inv()).as_rotvec(), 0.0015 * (joints - measured)]

        cost = residual(q)
        if np.linalg.norm(cost[:3]) < 2e-5 and np.linalg.norm(cost[3:6]) < 2e-4:
            return q
        lower, upper = limits.T
        start = np.clip(measured, lower + 1e-11, upper - 1e-11)
        solution = least_squares(residual, start, bounds=(lower, upper), max_nfev=60,
                                 ftol=1e-10, gtol=2e-9, xtol=1e-10)
        return solution.x if np.linalg.norm(solution.fun) < np.linalg.norm(cost) else q

    def collision_aabbs(self):
        """World AABB for each frozen collision geom, in geom-id order."""
        links = self._links()[self._aabb_link_indices]
        rot = Rot.from_quat(links[:, 3:])
        centers = links[:, :3] + rot.apply(self._aabb_centers)
        axes = rot.as_matrix() @ self._aabb_axes
        half = np.einsum("nij,nj->ni", np.abs(axes), self._aabb_half)
        return centers - half, centers + half

    def tactile_mounts(self):
        return {
            s: dict(
                parent_path=p,
                center=[0, -0.0066, 0.01875],
                normal=[0, -1, 0],
                image_right=[1, 0, 0],
                width_m=0.022,
                height_m=0.0375,
            )
            for s, p in self.jaw_paths.items()
        }


def build_robot(stage, instance_dir, roboarc_root):
    from .pad_materials import apply_pad_material_pairs

    robot = FrozenRobot(stage, instance_dir, roboarc_root)
    robot.pad_pair_aliases = apply_pad_material_pairs(robot)
    robot.pad_pair_aliases.update(robot.static_shape_sources)
    from ..roboarc_lite.core.convex_envelopes import install_shapes

    partitions = install_shapes(stage, tuple(robot.roles))
    for original, cells in partitions.items():
        for cell in cells:
            robot.roles[cell] = robot.roles[original]
            robot.pad_pair_aliases[cell] = robot.pad_pair_aliases.get(original, original)
    return robot
