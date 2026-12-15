#!/usr/bin/env python3
"""Build the five F5 assets with Blender 5.3 (metres, Z up).

blender -b --factory-startup --python-exit-code 1 -P scripts/cad_f5_blender.py
The working mesh is in mm until the final bake. No plugins or external textures.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
USD = ROOT / "assets" / "usd"
OBJ = ROOT / "assets" / "meshes"

# Read the cutting lists without importing the robot runtime in Blender.
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "f5_stock", ROOT / "roboexact/tasks/f5_blind_dovetail_wedge/assets.py"
)
stock = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stock
spec.loader.exec_module(stock)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    for name, (rgb, metal, rough, _) in stock.MATERIALS.items():
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*rgb, 1.0)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*rgb, 1.0)
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Roughness"].default_value = rough
        if name in ("Ebony", "Maple", "Walnut", "Crimson"):
            shader.inputs["Coat Weight"].default_value = 0.19
            shader.inputs["Coat Roughness"].default_value = 0.26


def mesh_object(name, vertices, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def edit(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    return bm


def commit(bm, obj):
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def simplify(obj):
    bm = edit(obj)
    bmesh.ops.dissolve_limit(
        bm, angle_limit=0.001, use_dissolve_boundaries=False,
        verts=list(bm.verts), edges=list(bm.edges),
    )
    commit(bm, obj)


def solid(name, parts):
    straight = [p for p in parts if np.array_equal(p.basis, np.eye(3))]
    obj = mesh_object(name, *stock.box_skin(straight))
    simplify(obj)
    bpy.context.view_layer.objects.active = obj
    for p in parts:
        if p in straight:
            continue
        cutter = mesh_object(p.name, p.corners(), [
            (0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
            (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5),
        ])
        mod = obj.modifiers.new("Mill", "BOOLEAN")
        mod.operation = "UNION"
        mod.solver = "EXACT"
        mod.object = cutter
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)
    simplify(obj)
    return obj


def machine_grip(bm, tenon):
    """Rebuild both jaw lands with three eased flutes and a vertical index."""
    x0, x1, width, center, z0 = (-58, -6, 18, -25, 8) if tenon else (-96, -66, 16, -85, 0)
    for d in (-1, 1):
        # Restrict the patch to the planar land. Leave a frame for edge rolling.
        face = next(f for f in bm.faces if abs(f.calc_center_median().y - d * width) < 1e-4
                    and f.calc_area() > (x1 - x0) * 43)
        rim = list(face.verts)
        boundary = [bm.verts.new((x, d * width, z)) for x in (x0+2, x1-2) for z in (-20, 20)]
        bmesh.ops.delete(bm, geom=[face], context="FACES_ONLY")
        # The shoulder can split a land edge. Preserve those rim vertices.
        corners = [i for i,v in enumerate(rim) if abs(v.co.z) > 21.99]
        for i,j in zip(corners, corners[1:]+corners[:1]):
            arc = rim[i:j+1] if i < j else rim[i:]+rim[:j+1]
            def inside(v):
                return boundary[2 * (v.co.x > x0+1) + (v.co.z > 0)]
            bm.faces.new(arc + [inside(arc[-1]), inside(arc[0])])
        xs = sorted(set([x0+2, x0+3.5, x0+5, x1-5, x1-3.5, x1-2]
                        + [center + i * 0.15 for i in range(-7, 8)]))
        zs = sorted(set([-20, 20, z0-10, z0+10] +
                        [z0 + k + i * 0.2 for k in (-5.2, 0, 5.2) for i in range(-7, 8)]))
        def groove(t):
            t = max(0, 1 - abs(t))
            return t * t * (3 - 2 * t)

        grid = {}
        for i, x in enumerate(xs):
            for j, z in enumerate(zs):
                if i in (0, len(xs)-1) and j in (0, len(zs)-1):
                    v = boundary[2 * (i > 0) + (j > 0)]
                else:
                    cut = max(0.72 * groove((z-z0-k)/1.35) for k in (-5.2, 0, 5.2))
                    cut = max(cut, 0.85 * groove((x-center)/1.05) * min(1, (10-abs(z-z0))/2))
                    cut *= min(1, (x-x0-2)/3, (x1-2-x)/3)
                    v = bm.verts.new((x, d * (width-cut), z))
                grid[i, j] = v
        # Split the four frame edges at the same samples as the recessed patch.
        for side in ([grid[i, j] for i in range(len(xs))] for j in [0, len(zs)-1]):
            split_frame(bm, side)
        for side in ([grid[i, j] for j in range(len(zs))] for i in [0, len(xs)-1]):
            split_frame(bm, side)
        for i in range(1, len(xs)):
            for j in range(1, len(zs)):
                vs = [grid[i-1, j-1], grid[i-1, j], grid[i, j], grid[i, j-1]]
                bm.faces.new(vs if d > 0 else vs[::-1])


def split_frame(bm, side):
    a, b = side[0], side[-1]
    edge = bm.edges.get((a, b))
    frame = edge.link_faces[0]
    vs = list(frame.verts)
    i = vs.index(a)
    if vs[(i+1) % len(vs)] != b:
        side, i = side[::-1], vs.index(b)
    vs = vs[i:] + vs[:i]
    bmesh.ops.delete(bm, geom=[edge], context="EDGES")
    bm.faces.new(side + vs[2:])


def machine(obj, part):
    bm = edit(obj)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0002)
    bm.normal_update()
    if part in ("tenon", "wedge"):
        machine_grip(bm, part == "tenon")
    # Roll the exposed edges. Leave every internal guide, cam and stop sharp.
    def outer(e):
        p, q = [v.co for v in e.verts]
        x, y, z = (p + q) / 2
        if part == "mortise":
            return (z < -25.1 or (abs(y) > 139.9 or z > 49.9) and e.calc_length() > 6)
        if part == "stand":
            return z < 8 or (abs(p.z-q.z) > 10)
        end = -6 if part == "tenon" else -66
        return x < end - 0.1 and (abs(z) > 21.9 or x < end - (51.9 if part == "tenon" else 29.9))

    edges = [e for e in bm.edges if outer(e) and e.is_manifold and e.calc_face_angle() > 1.5 and e.is_convex]
    bmesh.ops.bevel(bm, geom=edges, offset=0.85 if part != "stand" else 0.55,
                    segments=3, affect="EDGES", clamp_overlap=part != "mortise")
    if part == "wedge":
        tip = [e for e in bm.edges if all(v.co.x > 41.99 for v in e.verts)]
        bmesh.ops.bevel(bm, geom=tip, offset=0.55, segments=1, affect="EDGES")
    # Scribe flush brass stringing, using planar face splits, never overlays.
    lines = {
        "tenon": ((0, [-56, -54, -10, -8]), (1, [-36, 36])),
        "wedge": ((0, [-94, -92, -70, -68, 23]),),
        "mortise": ((0, [6, 7]), (1, [s * t for s in (-1, 1) for t in (35, 36.5, 39, 122, 125, 133, 134)]),
                    (2, [-38.5, -21, -19.5, 19.5, 21])),
        "stand": ((2, [5, 6]),),
    }
    for axis, offsets in lines[part]:
        n = Vector((int(axis == 0), int(axis == 1), int(axis == 2)))
        for offset in offsets:
            bmesh.ops.bisect_plane(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                                   dist=1e-5, plane_co=n*offset, plane_no=n)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0002)
    bmesh.ops.triangulate(bm, faces=list(bm.faces), ngon_method="BEAUTY")
    commit(bm, obj)


def finish(obj, part):
    mesh = obj.data
    palette = list(stock.MATERIALS)
    for name in palette:
        mesh.materials.append(bpy.data.materials[name])
    for p in mesh.polygons:
        p.material_index = palette.index(stock.finish(part, p.center, p.normal))
    for v in mesh.vertices:
        v.co *= 0.001
    mesh.update()


def verify(obj, path=None):
    bm = edit(obj)
    nm = sum(not e.is_manifold for e in bm.edges)
    bad = sum(not e.is_contiguous for e in bm.edges)
    volume = bm.calc_volume(signed=True)
    print(f"{obj.name}: {len(bm.faces)} triangles, non-manifold={nm}, winding={bad}, "
          f"signed volume={volume * 1e6:.5f} cm^3", flush=True)
    assert nm == bad == 0 and volume > 0
    assert all(v.is_manifold for v in bm.verts)
    assert all(f.calc_area() > 1e-16 for f in bm.faces)
    bm.free()
    if path:
        mesh = obj.data
        with path.open("w", encoding="ascii", newline="\n") as out:
            out.write("# F5 metres, Z up, right handed\n")
            for v in mesh.vertices:
                out.write("v %.10g %.10g %.10g\n" % tuple(v.co))
            for f in mesh.polygons:
                out.write("f %d %d %d\n" % tuple(i+1 for i in f.vertices))


def export(name, obj):
    path = USD / (name + ".usd")
    bpy.ops.wm.usd_export(
        filepath=str(path), selected_objects_only=False, export_animation=False,
        export_normals=True, export_uvmaps=True, export_materials=True,
        generate_preview_surface=True, generate_materialx_network=False,
        export_textures_mode="KEEP", relative_paths=True, convert_orientation=False,
        root_prim_path="/Asset", meters_per_unit=1.0, export_lights=False, export_cameras=False,
    )
    stage = Usd.Stage.Open(str(path))
    assert stage.GetDefaultPrim().GetPath().pathString == "/Asset"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdGeom.GetStageUpAxis(stage) == "Z"
    prim = next(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and obj.name in str(p.GetPath()))
    mesh = UsdGeom.Mesh(prim)
    assert np.array_equal(mesh.GetPointsAttr().Get(), [tuple(v.co) for v in obj.data.vertices])
    assert np.array_equal(mesh.GetFaceVertexIndicesAttr().Get(), [i for f in obj.data.polygons for i in f.vertices])
    assert any(p.GetAttribute("info:id").Get() == "UsdPreviewSurface" for p in stage.Traverse())
    assert str(Path.home()) not in stage.GetRootLayer().ExportToString()


def main():
    USD.mkdir(parents=True, exist_ok=True)
    OBJ.mkdir(parents=True, exist_ok=True)
    for part, usd, obj_name, parts in [
        ("tenon", "f5_dovetail_tenon", "f5_dovetail_tenon", stock.tenon_boxes()),
        ("wedge", "f5_locking_wedge", "f5_locking_wedge", stock.wedge_boxes()),
        ("stand", "f5_staging_stand", None, stock.stand_boxes()),
        *(("mortise", "f5_mortise_beam_"+tag, "f5_mortise_"+tag, stock.mortise_boxes(1))
          for d, tag in [(1, "pos_y"), (-1, "neg_y")]),
    ]:
        reset()
        obj = solid(usd, parts)
        machine(obj, part)
        if usd.endswith("neg_y"):
            for v in obj.data.vertices:
                v.co.y *= -1
            obj.data.flip_normals()
            obj.data.update()
        finish(obj, part)
        verify(obj, OBJ / (obj_name + ".obj") if obj_name else None)
        if part == "mortise":
            for i, brush in enumerate(stock.brushes()):
                seal = mesh_object("OpticalBrush_%d" % i, *stock.box_skin([brush]))
                seal.data.materials.append(bpy.data.materials["Brush"])
                for v in seal.data.vertices:
                    v.co *= 0.001
        export(usd, obj)


if __name__ == "__main__":
    main()
