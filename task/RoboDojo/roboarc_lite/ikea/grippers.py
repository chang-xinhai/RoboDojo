"""Bind the published bimanual drives, finger couplings and furniture contact shapes."""
import mujoco
import numpy as np


def _kyrre_tray_mesh(half_size, max_cell_m=0.005):
    """Subdivide both horizontal faces of the finite tray and close its four sides."""
    nx, ny = np.ceil(2 * np.asarray(half_size[:2]) / max_cell_m).astype(int)
    xs, ys = np.linspace(-1, 1, nx + 1), np.linspace(-1, 1, ny + 1)
    points = [(x, y, z) for z in (-1., 1.) for y in ys for x in xs]
    plane = (nx + 1) * (ny + 1)
    triangles = []
    for j in range(ny):
        for i in range(nx):
            sw = j * (nx + 1) + i
            se, nw = sw + 1, sw + nx + 1
            ne = nw + 1
            triangles.extend(((sw, ne, se), (sw, nw, ne),
                              (sw + plane, se + plane, ne + plane),
                              (sw + plane, ne + plane, nw + plane)))
    # Trace the rim counterclockwise, visiting each corner exactly once.
    south = range(nx + 1)
    east = range(2 * nx + 1, plane, nx + 1)
    north = range(plane - 2, ny * (nx + 1) - 1, -1)
    west = range((ny - 1) * (nx + 1), 0, -nx - 1)
    rim = [*south, *east, *north, *west]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        triangles.extend(((a, b, b + plane), (a, b + plane, a + plane)))
    return points, triangles


class IkeaAdapter:
    angular_contact_friction = True

    def __init__(self, name, camera=None):
        self.name = name
        self.drives=[]
        self.period=1 if name=="stegesund" else 4
        self.probe=False
        self.camera = camera

    def sampled(self, step):
        return self.probe or step % self.period == 0

    def needs_contacts(self, env):
        return self.sampled(env.substep+1)

    def needs_full_shadow(self, env):
        # Rules consume pre-integration body kinematics and post-integration
        # joint coordinates. Read both sides of every rule sample.
        return self.sampled(env.substep + 1) or self.sampled(env.substep + 2)

    def author_colliders(self, author):
        # Retain the complete visible release surface. The collision pieces
        # make PhysX cook the source polyhedra without rounding off their rims.
        from pxr import UsdGeom

        from ..rigid.finger_hulls import _bisect, install_cells, preserve_finger_hulls
        if self.name == "svallet":
            preserve_finger_hulls(author, preserve_visual=True)
        elif self.name == "ikea365":
            geom = int(author.m.geom("same_screw_thr_core").id)
            mesh = UsdGeom.Mesh.Get(author.stage, author.shapes[geom])
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            axis = int(np.argmin(np.ptp(points, axis=0)))
            install_cells(author, geom, _bisect(points, axis=axis),
                          suffix="threadCore", preserve_visual=True)
        elif self.name == "stegesund":
            # The full-length struts can select a face normal despite separation
            # along an edge pair. Four exact longitudinal cells retain their union.
            for name in ("half_A/g028", "half_B/g028"):
                geom = int(author.m.geom(name).id)
                mesh = UsdGeom.Mesh.Get(author.stage, author.shapes[geom])
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
                axis = int(np.argmax(np.ptp(points, axis=0)))
                cells = [quarter for half in _bisect(points, axis) for quarter in _bisect(half, axis)]
                install_cells(author, geom, cells, suffix="strutCell", preserve_visual=True)
            for name in ("half_A/g062", "half_B/g062", "rod/g000"):
                geom = int(author.m.geom(name).id)
                mesh = UsdGeom.Mesh.Get(author.stage, author.shapes[geom])
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
                radial_axis = int(np.argmin(np.ptp(points, axis=0)))
                install_cells(author, geom, _bisect(points, axis=radial_axis),
                              suffix="radial", preserve_visual=True)

    def author(self, env):
        # The PhysX convex cooker uses a length-dependent vertex tolerance.
        # Re-express small collision meshes in a larger local unit, preserving
        # all world vertices with the reciprocal uniform transform.
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt
        model = env.model
        if self.name == "kyrre":
            env.sim.get_physics_context().set_solver_type("PGS")
        # These permanent, named rail equalities are part of each IKEA
        # gripper. Other named equalities in the release are event-driven welds.
        for i in np.flatnonzero(model.eq_type == int(mujoco.mjtEq.mjEQ_JOINT)):
            name = model.equality(i).name
            if not name.endswith("finger_coupling"):
                continue
            a, b = int(model.eq_obj1id[i]), int(model.eq_obj2id[i])
            if not (model.eq_active0[i] and model.jnt_type[a] == model.jnt_type[b] == int(mujoco.mjtJoint.mjJNT_SLIDE)
                    and np.array_equal(model.eq_data[i, :5], [0., 1., 0., 0., 0.])):
                raise ValueError(f"Unexpected source rail coupling {name}")
            # The PhysX parser names its reduced-coordinate axes rotX/Y/Z
            # even for a prismatic one-DOF joint.
            prim = env.author.joints[a].GetPrim()
            mimic = PhysxSchema.PhysxMimicJointAPI(prim, "rotX")
            if (not prim.HasAPI(PhysxSchema.PhysxMimicJointAPI, "rotX")
                    or mimic.GetReferenceJointRel().GetTargets() != [env.author.joints[b].GetPath()]
                    or mimic.GetReferenceJointAxisAttr().Get() != "rotX"
                    or mimic.GetGearingAttr().Get() != -1. or mimic.GetOffsetAttr().Get() != 0.):
                raise ValueError(f"The PhysX articulation is missing the published rail coupling {name}")
            # A 1:1 ratio still permits elastic rail deflection. The sources
            # use a 0.020 s constraint time for ViperX and 0.005 s for Panda.
            # Calibrated two-rail fixtures match a 2 N source deflection of
            # 0.433/0.047 mm to 0.463/0.059 mm, respectively.
            frequency, damping = (208.0, 4.2) if self.name == "svallet" else (850.0, 4.3)
            mimic.CreateNaturalFrequencyAttr(frequency)
            mimic.CreateDampingRatioAttr(damping)
        if self.camera:
            from .surface import source_floor, source_lights
            self.texture_assets = source_floor(env)
            source_lights(env, self.camera)
        for geom_id, path in env.author.shapes.items():
            geom_name = model.geom(geom_id).name
            tray_floor = self.name == "kyrre" and geom_name == "partsbox_floor"
            if model.geom_bodyid[geom_id] == 0 and (geom_name.startswith("shade_post_") or tray_floor):
                # A static triangle mesh preserves all six measured faces. The
                # box/convex narrow phase gives a false sideways impulse at the
                # coplanar shade supports and an unbalanced thread-to-tray
                # support manifold on the horizontal KYRRE screw.
                mesh=UsdGeom.Mesh.Define(env.stage,path)
                if tray_floor:
                    points, triangles = _kyrre_tray_mesh(model.geom_size[geom_id])
                    mesh.CreatePointsAttr(points)
                    mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
                    mesh.CreateFaceVertexIndicesAttr(np.asarray(triangles).ravel().tolist())
                else:
                    mesh.CreatePointsAttr([(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                                           (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)])
                    mesh.CreateFaceVertexCountsAttr([3]*12)
                    mesh.CreateFaceVertexIndicesAttr([0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,
                                                      1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7])
                mesh.CreateSubdivisionSchemeAttr("none")
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
                continue
            if int(env.model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            shape=UsdGeom.Mesh.Get(env.stage,path)
            points=np.asarray(shape.GetPointsAttr().Get(),dtype=np.float32)
            size=float(np.ptp(points,axis=0).max())
            if 0 < size < .25:
                factor=2. ** int(np.ceil(np.log2(.5/size)))
                shape.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points*factor))
                shape.AddScaleOp().Set(Gf.Vec3f(*[1./factor]*3))

        if self.name == "stegesund":
            from .rod_support import bind_rod_support
            bind_rod_support(env.author)
        elif self.name == "svallet":
            from .shade_contact import bind_shade_pads
            bind_shade_pads(env)

    def finalize_contact_shapes(self, env):
        if self.name == "svallet":
            from .shade_contact import finalize_shade_pads
            finalize_shade_pads(env)
        elif self.name == "ikea365":
            from .driver_crosshead import bind_driver_crosshead
            bind_driver_crosshead(env)

    def initialize(self, env):
        m=env.model
        self.drives=[]
        for aid in np.flatnonzero(m.actuator_trntype == int(mujoco.mjtTrn.mjTRN_TENDON)):
            tendon=int(m.actuator_trnid[aid,0])
            start=int(m.tendon_adr[tendon])
            indices=np.arange(start,start+int(m.tendon_num[tendon]))
            if not np.all(m.wrap_type[indices]==int(mujoco.mjtWrap.mjWRAP_JOINT)):
                raise ValueError("The IKEA gripper requires a fixed tendon over two finger joints")
            joints=m.wrap_objid[indices]
            coefficients=m.wrap_prm[indices]*m.actuator_gear[aid,0]
            for _,view,dofs,joint_ids,_ in env.arts:
                by_id=dict(zip(joint_ids.tolist(),dofs.tolist()))
                if all(j in by_id for j in joints):
                    slots=np.array([by_id[j] for j in joints])
                    binding=dict(actuator=int(aid),view=view,dofs=slots,qpos=m.jnt_qposadr[joints].copy(),
                                 qvel=m.jnt_dofadr[joints].copy(),coefficients=coefficients.copy(),
                                 effort=np.zeros((1,view.max_dofs),dtype=np.float32))
                    self.drives.append(binding)
                    break
            else:
                raise ValueError(f"No PhysX articulation contains both rails of {m.actuator(aid).name}")

    def before_substep(self, env):
        m,d=env.model,env.data
        for binding in self.drives:
            i=binding["actuator"]
            jac=binding["coefficients"]
            view=binding["view"]
            slots=binding["dofs"]
            positions=view.get_dof_positions()[0,slots]+m.qpos0[binding["qpos"]]
            speeds=view.get_dof_velocities()[0,slots]
            length=jac @ positions
            speed=jac @ speeds
            b=m.actuator_biasprm[i]
            force=m.actuator_gainprm[i,0]*d.ctrl[i]+b[0]+b[1]*length+b[2]*speed
            if m.actuator_forcelimited[i]:
                force=np.clip(force,*m.actuator_forcerange[i])
            # Each finger sees the tendon force multiplied by its moment arm.
            effort=binding["effort"]
            effort[0,binding["dofs"]]=jac*force
            binding["view"].set_dof_actuation_forces(effort,env._idx)
