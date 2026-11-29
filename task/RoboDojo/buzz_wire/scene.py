"""Import the frozen collision compounds, inertia and generated source visual assets."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation
import trimesh

PATHS = {
    "ground": "/World/Ground",
    "table": "/World/Table",
    "wire_base::base": "/World/Deck",
    "wire::wire": "/World/Wire",
    "wand::wand": "/World/Wand",
}


def numbers(node, key, default):
    return np.fromstring(node.get(key, default), sep=" ")


def transform(prim, pos, quat, scale=None):
    xf = UsdGeom.Xformable(prim)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def mesh_prim(stage, path, mesh):
    prim = UsdGeom.Mesh.Define(stage, path)
    prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
    prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).ravel()))
    prim.CreateSubdivisionSchemeAttr("none")
    return prim


def visual_parts(stage, root, urdf, folder):
    for index, vis in enumerate(ET.parse(urdf).findall("link/visual")):
        ref = vis.find("geometry/mesh")
        file = folder / ref.get("filename")
        scene = trimesh.load(file, force="scene", process=False)
        for part, node in enumerate(scene.graph.nodes_geometry):
            matrix, geom_name = scene.graph[node]
            mesh = scene.geometry[geom_name].copy()
            mesh.apply_transform(matrix)
            origin = vis.find("origin")
            if origin is not None:
                mesh.apply_transform(trimesh.transformations.euler_matrix(*numbers(origin, "rpy", "0 0 0")))
                mesh.apply_translation(numbers(origin, "xyz", "0 0 0"))
            path = f"{root}/visual_{index}_{part}"
            geo = mesh_prim(stage, path, mesh)
            pbr = mesh.visual.material
            rgba = np.ones(4) if pbr.baseColorFactor is None else np.asarray(pbr.baseColorFactor, dtype=float) / 255.0
            color = Gf.Vec3f(*map(float, rgba[:3]))
            geo.CreateDisplayColorAttr([color])
            mat = UsdShade.Material.Define(stage, path + "/Material")
            surface = UsdShade.Shader.Define(stage, path + "/Material/PBR")
            surface.CreateIdAttr("UsdPreviewSurface")
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
            surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(pbr.metallicFactor or 0.0))
            surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
                float(pbr.roughnessFactor if pbr.roughnessFactor is not None else 0.5)
            )
            if pbr.baseColorTexture is not None and mesh.visual.uv is not None:
                filename = (folder / f"{file.stem}_{part}_color.png").resolve()
                pbr.baseColorTexture.save(filename)
                uv = UsdGeom.PrimvarsAPI(geo).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
                uv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(mesh.visual.uv, dtype=np.float32)))
                tex = UsdShade.Shader.Define(stage, path + "/Material/Texture")
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(filename)))
                tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, rgba)))
                reader = UsdShade.Shader.Define(stage, path + "/Material/UV")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                surface.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
            mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat)


def author_scene(stage, xml, scene_dir, task, visual_dir):
    assets = {node.get("name"): scene_dir / node.get("file") for node in xml.findall("asset/mesh")}
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    roles = {}
    visual_dir = Path(visual_dir)
    visual_dir.mkdir(parents=True, exist_ok=True)
    task.declare(visual_dir, task.table_height_m)
    for node in xml.findall("worldbody/body"):
        if node.get("name") == "robot":
            continue
        root = PATHS[node.get("name")]
        body = UsdGeom.Xform.Define(stage, root).GetPrim()
        transform(body, numbers(node, "pos", "0 0 0"), numbers(node, "quat", "1 0 0 0"))
        if node.find("freejoint") is not None:
            UsdPhysics.RigidBodyAPI.Apply(body)
            phys = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
            phys.CreateSleepThresholdAttr(0.0)
            phys.CreateLinearDampingAttr(0.0)
            phys.CreateAngularDampingAttr(0.0)
            phys.CreateSolverPositionIterationCountAttr(16)
            phys.CreateSolverVelocityIterationCountAttr(4)
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
            inertia = node.find("inertial")
            mass = UsdPhysics.MassAPI.Apply(body)
            mass.CreateMassAttr(float(inertia.get("mass")))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*numbers(inertia, "pos", "0 0 0")))
            xx, yy, zz, xy, xz, yz = numbers(inertia, "fullinertia", "")
            values, axes = np.linalg.eigh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
            mass.CreatePrincipalAxesAttr(Gf.Quatf(*Rotation.from_matrix(axes).as_quat()[[3, 0, 1, 2]]))
        friction_value = 0.3 if root == "/World/Wand" else 1.0
        mat = UsdShade.Material.Define(stage, root + "/Friction")
        physics_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics_mat.CreateDynamicFrictionAttr(friction_value)
        physics_mat.CreateStaticFrictionAttr(friction_value)
        physics_mat.CreateRestitutionAttr(0.0)
        for index, geom in enumerate(node.findall("geom")):
            name, kind = geom.get("name"), geom.get("type")
            role = name.split("__")[1] if "__" in name else name
            path = f"{root}/{role}_{index}"
            pos = numbers(geom, "pos", "0 0 0")
            quat = numbers(geom, "quat", "1 0 0 0")
            size = numbers(geom, "size", "")
            scale = None
            if kind == "capsule":
                prim = UsdGeom.Capsule.Define(stage, path)
                prim.CreateRadiusAttr(float(size[0]))
                prim.CreateHeightAttr(float(2 * size[1]))
                prim.CreateAxisAttr("Z")
            elif kind == "box":
                prim = UsdGeom.Cube.Define(stage, path)
                prim.CreateSizeAttr(2.0)
                scale = size
            elif kind == "plane":
                # The released MuJoCo plane is infinite. Preserve the bounded
                # display slab separately from the analytic PhysX collider.
                prim = UsdGeom.Plane.Define(stage, path)
                prim.CreateAxisAttr("Z")
                prim.MakeInvisible()
                display = UsdGeom.Cube.Define(stage, path + "_surface")
                display.CreateSizeAttr(2.0)
                normal = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply([0.0, 0.0, 1.0])
                transform(display, pos - 0.01 * normal, quat, [3.0, 3.0, 0.01])
                display.CreateDisplayColorAttr([(0.20, 0.21, 0.22)])
            elif kind == "sphere":
                prim = UsdGeom.Sphere.Define(stage, path)
                prim.CreateRadiusAttr(float(size[0]))
            elif kind == "mesh":
                prim = mesh_prim(stage, path, trimesh.load(assets[geom.get("mesh")], force="mesh", process=False))
            else:
                raise ValueError(f"Unknown collision type {kind}")
            transform(prim, pos, quat, scale)
            collider = prim.GetPrim()
            UsdPhysics.CollisionAPI.Apply(collider)
            if kind == "mesh":
                UsdPhysics.MeshCollisionAPI.Apply(collider).CreateApproximationAttr("convexHull")
            api = PhysxSchema.PhysxCollisionAPI.Apply(collider)
            api.CreateContactOffsetAttr(0.00005)
            api.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(mat, materialPurpose="physics")
            if root in ("/World/Table", "/World/Ground"):
                prim.CreateDisplayColorAttr([(0.42, 0.44, 0.46) if root.endswith("Table") else (0.20, 0.21, 0.22)])
            else:
                prim.CreatePurposeAttr("guide")
                prim.CreateVisibilityAttr("invisible")
            roles[path] = role
        if root in ("/World/Deck", "/World/Wire", "/World/Wand"):
            file = {"/World/Deck": "base.urdf", "/World/Wire": "wire.urdf", "/World/Wand": "wand.urdf"}[root]
            visual_parts(stage, root, visual_dir / file, visual_dir)
    from .room import add_lab

    add_lab(stage, task)
    return roles
