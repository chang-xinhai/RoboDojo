"""Attach released visual geometry to the measured USD body frames."""

import hashlib
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
import trimesh

from ..buzz_wire.room import add_lab
from ..buzz_wire.scene import mesh_prim


def _verified(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Visual asset hash mismatch at {path}")
    return path


def _gltf_wrap_modes(filename, scene):
    """Match glTF primitive order to trimesh's unmerged geometry and retain both sampler axes."""
    if filename.suffix.lower() == ".glb":
        with filename.open("rb") as stream:
            header = stream.read(20)
            length, chunk = struct.unpack_from("<I4s", header, 12)
            if chunk != b"JSON":
                raise ValueError(f"Missing glTF JSON header in {filename}")
            gltf = json.loads(stream.read(length))
    else:
        gltf = json.loads(filename.read_text())
    primitives = [p for mesh in gltf.get("meshes", []) for p in mesh["primitives"]]
    # The trimesh loader keeps points, lines, triangles and triangle strips in file order.
    primitives = [p for p in primitives if p.get("mode", 4) in (0, 1, 4, 5)]
    modes = {10497: "repeat", 33071: "clamp", 33648: "mirror"}
    for geom, primitive in zip(scene.geometry.values(), primitives, strict=True):
        if "material" not in primitive:
            continue
        material = gltf["materials"][primitive["material"]]
        base = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if base is None:
            continue
        texture = gltf["textures"][base["index"]]
        sampler = gltf["samplers"][texture["sampler"]] if "sampler" in texture else {}
        geom.metadata["base_color_wrap"] = tuple(modes[sampler.get(axis, 10497)] for axis in ("wrapS", "wrapT"))


def _mesh_parts(filename, transform, scale):
    scene = trimesh.load(filename, force="scene", process=False)
    if filename.suffix.lower() in (".glb", ".gltf") and any(
        getattr(getattr(geom.visual, "material", None), "baseColorTexture", None) is not None
        for geom in scene.geometry.values()
    ):
        _gltf_wrap_modes(filename, scene)
    parts = []
    for node in sorted(scene.graph.nodes_geometry):
        local, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform @ np.diag([*scale, 1.0]) @ local)
        parts.append(mesh)
    return parts


def _render_mesh(stage, path, mesh, surface, texture_dir):
    geo = mesh_prim(stage, path, mesh)
    geo.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertex_normals, dtype=np.float32)))
    geo.SetNormalsInterpolation("vertex")
    use_colors = mesh.visual.kind in ("vertex", "face") and not surface.get("color")
    if use_colors:
        colors = mesh.visual.vertex_colors.astype(np.float32) / 255.0
        geo.CreateDisplayColorAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors[:, :3])))
        geo.GetDisplayColorPrimvar().SetInterpolation("vertex")
        if np.any(colors[:, 3] < 1):
            geo.CreateDisplayOpacityAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(colors[:, 3])))
            geo.GetDisplayOpacityPrimvar().SetInterpolation("vertex")
        return
    material = getattr(mesh.visual, "material", None)
    if hasattr(material, "to_pbr"):
        material = material.to_pbr()
    base = getattr(material, "baseColorFactor", None)
    rgba = np.r_[1.0, 1.0, 1.0, 1.0] if base is None else np.asarray(base) / 255.0
    if surface.get("color"):
        color = surface["color"]
        rgba[: len(color)] = color
    rgba[3] = surface.get("opacity", rgba[3])
    shader = _surface_shader(stage, path, geo, rgba, surface, material)
    image = getattr(material, "baseColorTexture", None)
    uv = getattr(mesh.visual, "uv", None)
    if image is not None and uv is not None and surface.get("emissive") is None:
        texture_dir.mkdir(exist_ok=True, parents=True)
        image = image.convert("RGBA")
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        filename = texture_dir / (digest + ".png")
        if not filename.exists():
            image.save(filename)
        primvar = UsdGeom.PrimvarsAPI(geo).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        primvar.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
        reader = UsdShade.Shader.Define(stage, path + "/Material/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Material/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(filename.resolve())))
        if "base_color_wrap" in mesh.metadata:
            for axis, mode in zip(("wrapS", "wrapT"), mesh.metadata["base_color_wrap"], strict=True):
                tex.CreateInput(axis, Sdf.ValueTypeNames.Token).Set(mode)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, rgba)))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")


def _surface_shader(stage, path, geo, rgba, surface, material=None):
    geo.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgba[:3]))])
    mat = UsdShade.Material.Define(stage, path + "/Material")
    shader = UsdShade.Shader.Define(stage, path + "/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgba[:3])))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
    for name, source, default in (("roughness", "roughnessFactor", 0.5), ("metallic", "metallicFactor", 0.0)):
        val = surface.get(name, getattr(material, source, None))
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(default if val is None else val))
    if surface.get("emissive") is not None:
        # Nyx's marker material uses black albedo and full metalness.
        # At the release camera exposure, 0.35 converts its emitted radiance to the RTX preview scale.
        shader.GetInput("diffuseColor").Set(Gf.Vec3f(0.0))
        shader.GetInput("metallic").Set(1.0)
        emission = 0.35 * np.asarray(surface["emissive"][:3])
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, emission)))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat)
    return shader


def bind(task, instance_folder, texture_dir):
    folder = instance_folder / "source_visuals"
    data = json.loads((folder / "visual_bindings.json").read_text())
    if data.get("version", 0) < 2:
        raise ValueError("Prepare the released puzzle visuals before recording")
    meta = json.loads((instance_folder / "instance_assets/mujoco/scene.json").read_text())["entities"]
    author, stage, model = task.author, task.stage, task.model
    before = {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    counts, skipped, primitives = {}, {}, {}

    def body_id(entity, link):
        mapping = {v["name"]: v["body"] for v in meta.get(entity, {}).get("links", [])}
        for name in (
            mapping.get(link),
            link if entity == "robot" else None,
            f"{entity}::{link}",
            entity if link == entity else None,
        ):
            if name in task.body_paths:
                return model.body(name).id
        return None

    def show(entity, link, parts, surface):
        bid = body_id(entity, link)
        if bid is None or not parts:
            skipped.setdefault(entity, []).append(link)
            return
        path = author.paths[bid]
        for idx, mesh in enumerate(parts):
            _render_mesh(stage, f"{path}/released_{idx}", mesh, surface, texture_dir)
        counts[entity] = counts.get(entity, 0) + len(parts)
        owner = author.paths[author.owner[bid]]
        for gid in np.flatnonzero(model.geom_bodyid == bid):
            prim = stage.GetPrimAtPath(f"{owner}/g{gid}")
            if prim:
                UsdGeom.Imageable(prim).GetVisibilityAttr().Set("invisible")

    # The source MJCF collision exporter omits appearance for declared primitives.
    # Their original EntitySpecs carry the rendered shape, dimensions and coating.
    for spec in task.source_world._specs:
        kind = spec.morph_type
        if spec.physics_model != "rigid" or kind not in ("box", "sphere", "cylinder"):
            continue
        entity = spec.name
        bid = body_id(entity, entity)
        if bid is None:
            raise ValueError(f"Missing body for released {kind} visual {entity}")
        path = author.paths[bid] + "/released_primitive"
        options = spec.morph_options
        if kind == "box":
            geo = UsdGeom.Cube.Define(stage, path)
            geo.CreateSizeAttr(1.0)
            geo.AddScaleOp().Set(Gf.Vec3f(*map(float, options["size"])))
        elif kind == "sphere":
            geo = UsdGeom.Sphere.Define(stage, path)
            geo.CreateRadiusAttr(float(options["radius"]))
        else:
            geo = UsdGeom.Cylinder.Define(stage, path)
            geo.CreateAxisAttr("Z")
            geo.CreateRadiusAttr(float(options["radius"]))
            geo.CreateHeightAttr(float(options["height"]))
        surface = dict(spec.surface)
        rgba = list(surface.get("color", (1., 1., 1.)))
        if len(rgba) == 3:
            rgba.append(1.)
        rgba[3] = surface.get("opacity", rgba[3])
        _surface_shader(stage, path, geo, rgba, surface)
        owner = author.paths[author.owner[bid]]
        for gid in np.flatnonzero(model.geom_bodyid == bid):
            collider = stage.GetPrimAtPath(f"{owner}/g{gid}")
            if collider:
                UsdGeom.Imageable(collider).MakeInvisible()
        primitives[entity] = {"kind": kind, "rgba": rgba, "path": path}

    for entity, spec in data["compiled_mjcf"].items():
        file = _verified(folder / spec["file"], spec["sha256"])
        with np.load(file, allow_pickle=False) as values:
            for i, name in enumerate(spec["links"]):
                mesh = trimesh.Trimesh(
                    vertices=values[f"v{i}"],
                    faces=values[f"f{i}"],
                    vertex_normals=values[f"n{i}"],
                    vertex_colors=values[f"c{i}"],
                    process=False,
                )
                show(entity, name, [mesh], {})

    for entity, spec in data["entities"].items():
        if not spec["sha256"] or spec["physics_model"] != "rigid" or spec["kind"] not in ("urdf", "mesh"):
            continue
        record = meta.get(entity, {})
        if record.get("kind") in ("rope_chain", "pbd_cloth"):
            continue
        filename = _verified(folder / spec["path"], spec["sha256"])
        surface = spec["surface"]
        if spec["kind"] == "mesh":
            scale = np.broadcast_to(spec["options"].get("scale", 1.0), (3,))
            rot = np.eye(4)
            if filename.suffix.lower() in (".glb", ".gltf") and not spec["options"].get("file_meshes_are_zup"):
                rot = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
            show(entity, entity, _mesh_parts(filename, rot, scale), surface)
            continue
        for link in ET.parse(filename).findall("link"):
            parts = []
            for visual in link.findall("visual"):
                ref = visual.find("geometry/mesh")
                if ref is None:
                    raise ValueError(f"Unexpected visual shape in {filename}")
                src = filename.parent / ref.attrib["filename"].removeprefix("package://")
                _verified(src, data["verified_assets"][str(src.relative_to(folder))])
                origin = visual.find("origin")
                xyz, rpy = [
                    np.fromstring(origin.get(k, "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
                    for k in ("xyz", "rpy")
                ]
                matrix = trimesh.transformations.euler_matrix(*rpy)
                matrix[:3, 3] = xyz
                parts.extend(_mesh_parts(src, matrix, np.fromstring(ref.get("scale", "1 1 1"), sep=" ")))
            if parts:
                show(entity, link.attrib["name"], parts, surface)

    bid = model.body("table").id
    owner = author.paths[author.owner[bid]]
    table = [stage.GetPrimAtPath(f"{owner}/g{gid}") for gid in np.flatnonzero(model.geom_bodyid == bid)]
    add_lab(stage, task, presentation=data["presentation"], table_prims=table)
    default_light = stage.GetPrimAtPath("/World/Environment")
    if default_light and default_light.GetTypeName() == "DomeLight":
        UsdGeom.Imageable(default_light).MakeInvisible()
    after = {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    if before != after:
        raise RuntimeError("Visual overlay altered the scene collision shapes")
    return {
        "released_visual_meshes": counts,
        "declared_primitives": primitives,
        "unbound_source_links": skipped,
        "colliders_before_and_after": len(after),
        "visual_bindings_sha256": hashlib.sha256((folder / "visual_bindings.json").read_bytes()).hexdigest(),
    }
