#!/usr/bin/env python3
"""Machine the F5 sliding lock in mm and bake right-handed, Z-up metre assets.

    /opt/homebrew/bin/blender --background --python scripts/cad_f5_blender.py

The 280 x 115 mm portal is registered at the mouth, with feet at Z=-160.
The only handed surfaces are the two tactile OBJs. Cut the visible beam
independently, with a blind 25 mm pocket, then reflect its finished half
once at build time. No renderer needs the direction to draw this asset.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from math import cos, pi, sin, tan
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from pxr import Sdf, Usd, UsdGeom, UsdShade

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
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*rgb, 1.0)
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Roughness"].default_value = rough
        if name in ("Oak", "Maple", "Walnut", "Crimson"):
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
    obj.data.materials.clear()  # Boolean unions can introduce an empty slot.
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


PALETTE = list(stock.MATERIALS)


def assign(obj, material):
    for name in PALETTE:
        obj.data.materials.append(bpy.data.materials[name])
    for face in obj.data.polygons:
        name = material(face.center, face.normal) if callable(material) else material
        face.material_index = PALETTE.index(name)


def section(bm, axis, offsets):
    n = Vector(np.eye(3)[axis])
    for offset in offsets:
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                               dist=1e-5, plane_co=n*offset, plane_no=n)


def machine(obj, part):
    """Ease exposed corners, leaving all joint bearing faces sharp."""
    bm = edit(obj)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0002)
    bm.normal_update()
    if part in ("tenon", "wedge"):
        machine_grip(bm, part == "tenon")

    def outer(e):
        p, q = [v.co for v in e.verts]
        x, y, z = (p + q) / 2
        if part == "touch":
            # At the front of the sill a 0.4 mm land is too narrow for
            # the 0.85 mm roundover. Keep this outside corner square.
            if abs(z + 25) < 0.01 and min(p.x, q.x) < 3:
                return False
            return z < -25.1 or ((abs(y) > 139.9 or z > 49.9) and e.calc_length() > 6)
        if part == "beam":
            return (abs(y) > 139.9 or z > 49.9 or z < -24.99 or (x < 0.01 and abs(y) < 60))
        if part == "stand":
            return z < 8 or abs(p.z-q.z) > 10
        end = -6 if part == "tenon" else -66
        return x < end - 0.1 and (abs(z) > 21.9 or x < end - (51.9 if part == "tenon" else 29.9))

    edges = [e for e in bm.edges if outer(e) and e.is_manifold and e.calc_face_angle() > 1.5 and e.is_convex]
    bmesh.ops.bevel(bm, geom=edges, offset=0.55 if part == "stand" else 0.85,
                    segments=3, affect="EDGES", clamp_overlap=part not in ("touch", "beam"))
    if part == "wedge":
        tip = [e for e in bm.edges if all(v.co.x > 41.99 for v in e.verts)]
        bmesh.ops.bevel(bm, geom=tip, offset=0.55, segments=1, affect="EDGES")
    cuts = {
        "tenon": [(0, [-55, -53, -46, -44, -11, -9]), (1, [-38, -36, 36, 38])],
        "wedge": [(0, [-94, -92, -70, -68, -13, -9])],
        "stand": [(2, [4.6, 5.6, 20, 26, 28.5])],
        "beam": [(0, [25, 26.2, 109, 110]), (2, [-155, -153, -144, -142, -41, -39, 36, 37])],
        # Retain the original tactile seam cuts.
        "touch": [(0, [6, 7]),
                  (1, [s*t for s in (-1, 1) for t in (35, 36.5, 39, 122, 125, 133, 134)]),
                  (2, [-38.5, -21, -19.5, 19.5, 21])],
    }
    for axis, offsets in cuts[part]:
        section(bm, axis, offsets)
    if part == "touch":
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0002)
        bmesh.ops.triangulate(bm, faces=list(bm.faces), ngon_method="BEAUTY")
    commit(bm, obj)


def beam_stock():
    """Blind visual blank. No rails, stops or back-side lines of sight."""
    block = stock.block
    parts = [block("backing", (25, 115), (-140, 140), (-25, 50)),
             block("header", (0, 25), (-140, 140), (18, 50)),
             block("sill", (0, 25), (-140, 140), (-25, -18))]
    for d in (-1, 1):
        wing = (32*d, 48.5*d)
        parts += [
            block("outer", (0, 25), (48.5*d, 140*d), (-18, 18)),
            block("shelf", (0, 25), wing, (-18, -5)),
            block("keeper", (0, 25), wing, (5.4, 18)),
            block("foot", (4, 111), (105*d, 137*d), (-160, -150)),
            block("capital", (8, 107), (108*d, 134*d), (-33, -25)),
        ]
        for x in (13, 84):
            parts.append(block("post", (x, x+18), (112*d, 130*d), (-150, -33)))
    return parts


def beam_finish(p, normal):
    x, y, z = p
    if z < -25.01:
        if -155 < z < -153 or -144 < z < -142 or -41 < z < -39:
            return "Brass"
        if -142 < z < -41:
            return "Walnut" if abs(normal.x) > 0.98 else "Steel"
        return "Gunmetal"
    if x > 24.999 and (z > 36 or x > 109):
        return "Recess" if x < 26.2 or 36 < z < 37 or 109 < x < 110 else "Gunmetal"
    if x > 24.99 and abs(y) < 49 and -18 < z < 18:
        return "Brush"
    return "Oak"


def stand_finish(p, normal):
    if 4.6 < p.z < 5.6:
        return "Steel"
    if p.z > 28.5 or 26 < p.z < 27.51 or (p.z > 20 and p.x < 19):
        return "Flute"
    return "Steel" if p.z > 7.01 else "Gunmetal"


def grip_finish(tenon):
    def finish(p, normal):
        x, y, z = p
        y = abs(y)
        end, width, centre = (-6, 18, 8) if tenon else (-66, 16, 0)
        if x < end or (abs(x-end) < 1e-5 and normal.x > 0):
            if width-1.1 < y < width-0.045 and abs(normal.y) > 0.15 and abs(z-centre) < 10:
                return "Flute" if tenon else "Walnut"
            if tenon:
                if -55 < x < -53 or -46 < x < -44 or -11 < x < -9:
                    return "Steel"
                return "Maple" if -53 < x < -46 else "Silver"
            return "Brass" if -94 < x < -92 or -70 < x < -68 else "Crimson"
        if tenon:
            if x < -1 and 36 < y < 38:
                return "Walnut"
            return "Maple"
        if -66 < x < -13:
            return "Walnut" if abs(normal.y) > 0.9 else "Crimson"
        return "Crimson" if -9 < x < -6 else "Brass"

    return finish


def rectangle(u0, u1, v0, v1, chamfer=0):
    c = chamfer
    if not c:
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    return [(u0+c, v0), (u1-c, v0), (u1, v0+c), (u1, v1-c),
            (u1-c, v1), (u0+c, v1), (u0, v1-c), (u0, v0+c)]


def pocket(obj, plane, level, depth, paths, material):
    """Mill genuine recessed inlays, all within the original envelopes.

    Planes use local (Y,Z) from the front, (X,Y) from above and (X,Z)
    on the side. Each path is a separate closed cutter in the same pass.
    """
    origin, u, v, inward = {
        "front": ((level, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
        "top": ((0, 0, level), (1, 0, 0), (0, 1, 0), (0, 0, -1)),
        "side": ((0, level, 0), (1, 0, 0), (0, 0, 1), (0, -1 if level > 0 else 1, 0)),
    }[plane]
    verts, faces = [], []
    for poly in paths:
        start, n = len(verts), len(poly)
        for t in (-1, depth):
            for a, b in poly:
                verts.append(Vector(origin) + a*Vector(u) + b*Vector(v) + t*Vector(inward))
        faces.extend([range(start, start+n), range(start+n, start+2*n)])
        for i in range(n):
            a, b = start+i, start+(i+1) % n
            faces.append((a, b, b+n, a+n))
    cutter = mesh_object("Mill_" + material, verts, faces)
    bm = edit(cutter)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    commit(bm, cutter)
    cut(obj, cutter, material)


def cut(obj, cutter, material):
    assign(cutter, material)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("Inlay", "BOOLEAN")
    mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", cutter
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)


def sockets(obj, plane, level, centres, r):
    """Black counterbore, silver washer and dark six-flat keyway."""
    for radius, depth, n, metal in ((1, 0.20, 32, "Recess"), (0.82, 0.32, 32, "Silver"),
                                     (0.39, 1.18, 6, "Recess")):
        paths = [[(x + r*radius*cos(2*pi*i/n), y + r*radius*sin(2*pi*i/n))
                  for i in range(n)] for x, y in centres]
        pocket(obj, plane, level, depth, paths, metal)


def collar(z0, z1, top):
    """Flanks follow the 15 degree flare. Ring strips stop at the two tracks."""
    def w(z):
        return 32.9 + (18-z)*tan(stock.FLARE)

    def ring(a, b, height):
        h = z1 if top else z0
        foot = z0 if top else z1
        sign = 1 if top else -1
        outer = w(h) + b
        inner = w(h) + a
        return [(-w(foot)-b, foot), (-outer, h), (-outer+1.6, h+sign*height),
                (outer-1.6, h+sign*height), (outer, h), (w(foot)+b, foot),
                (w(foot)+a, foot), (inner, h), (-inner, h), (-w(foot)-a, foot)]

    return ring


def dress_beam(obj):
    assign(obj, beam_finish)
    # A shallow splayed reveal, with a continuous black shadow below the brass.
    # Leave the straight-sided 64 mm clearance all the way to the curtain.
    pocket(obj, "front", 0, 1.85, [[(-42.45, -18.12), (42.45, -18.12),
                                    (32.7, 18.12), (-32.7, 18.12)]], "Walnut")
    for top in (False, True):
        ring = collar(6.45, 19.4, True) if top else collar(-19.25, -6.05, False)
        pocket(obj, "front", 0, 0.25, [ring(0.15, 6.45, 5.1 if top else 4.1)], "Walnut")
        pocket(obj, "front", 0, 0.48, [ring(1.1, 5.5, 4.05 if top else 3.2)], "Brass")
    # Dark routed channels with a pair of outward-pointing brass chevrons.
    for y0, y1, half, chamfer, depth, metal in [
        (51, 92, 4.8, 3.0, 0.55, "Walnut"), (54, 76, 1.15, 0.45, 0.77, "Brass")
    ]:
        pocket(obj, "front", 0, depth, [rectangle(y0, y1, -half, half, chamfer)], metal)
    pocket(obj, "front", 0, 0.8, [
        [(y, -3.8), (y+2.8, -3.8), (y+6.7, 0), (y+2.8, 3.8),
         (y, 3.8), (y+3.9, 0)] for y in (77.8, 83.3)], "Brass")
    sockets(obj, "top", 50, [(x, y) for y in (57, 125) for x in (36, 104)], 4.9)
    sockets(obj, "front", 0, [(121, 29), (121, -6)], 4.3)
    sockets(obj, "top", -150, [(55, 121)], 4)
    # Recess the expansion joint between the timber lip and wraparound lid.
    pocket(obj, "top", 50, 0.55, [rectangle(25, 26.2, -141, 141)], "Recess")
    # A thin milled rim on the cover, clear of the centre seam and fasteners.
    pocket(obj, "top", 50, 0.45, [rectangle(31, 109, 133, 134.5, 0.5)], "Steel")


def dress_tenon(obj):
    assign(obj, grip_finish(True))
    # The end grain inset echoes the entry profile. Brushed rim and spine
    # remain readable with the head fully buried in the beam.
    for half, h, d, metal in [(14, 15, 0.25, "Flute"), (12.6, 13.5, 0.5, "Maple")]:
        w = half - 2*h*tan(stock.FLARE)
        pocket(obj, "front", -58, d, [[(-half, -h), (half, -h), (w, h), (-w, h)]], metal)
    for half, d, metal in [(12, 0.18, "Steel"), (10.5, 0.35, "Maple")]:
        pocket(obj, "top", 22, d, [[(-42, -half), (-42, half), (-14, half-7.5),
                                     (-14, 7.5-half)]], metal)
    # Scribe the true 15-degree flank in both side faces of the head.
    def line(x, sign, inset):
        return x, sign*(14 + (x-86)*tan(stock.FLARE) - inset)

    for side in (-24, 24):
        pocket(obj, "side", side, 0.24, [
            [line(x, d, dz) for x, dz in ((63, 1.15), (84, 1.15), (84, 2.45), (63, 2.45))]
            for d in (-1, 1)], "Walnut")
    # Outline the broad end of the dovetail pilot from above.
    pocket(obj, "top", 14, 1.28, [rectangle(82, 83.5, -23, 23)], "Walnut")


def dress_wedge(obj):
    assign(obj, grip_finish(False))
    pocket(obj, "front", -96, 0.28, [rectangle(-11, 11, -16.5, 16.5, 3)], "Walnut")
    pocket(obj, "front", -96, 0.5, [[(-8, -11), (8, -11), (8, -5), (-8, 11)]], "Brass")
    # +X points into the mortise. Keep the tool direction on the handle
    # as well as the tapered blade so it stays visible when seated.
    for z, start, step, length, half, metal in [
        (22, -90.5, 10, 7.1, 11.8, "Brass"), (-10, 9, 10, 7.1, 9.3, "Crimson")
    ]:
        paths = []
        for x in (start, start+step):
            paths.append([(x, -half), (x+4.2, -half), (x+length+4.2, 0),
                          (x+4.2, half), (x, half), (x+length, 0)])
        pocket(obj, "top", z, 0.25, paths, metal)


def dress_stand(obj):
    assign(obj, stand_finish)
    sockets(obj, "top", 7, [(x, y) for x in (-31, 90) for y in (-21, 21)], 3.1)
    # Each universal cradle has both support stations. Identify them on
    # the exposed rails without changing the pickup datum or footprint.
    pocket(obj, "top", 7, 0.3, [rectangle(32, 33, -25, -17)], "Brass")
    for text, x in (("TENON", 8), ("WEDGE", 57)):
        curve = bpy.data.curves.new(text, "FONT")
        curve.body, curve.align_x, curve.align_y = text, "CENTER", "CENTER"
        curve.extrude, curve.size, curve.resolution_u = 0.55, 9.0, 4
        label = bpy.data.objects.new(text, curve)
        bpy.context.collection.objects.link(label)
        label.location = (x, -21, 7.24)
        bpy.ops.object.select_all(action="DESELECT")
        label.select_set(True)
        bpy.context.view_layer.objects.active = label
        bpy.ops.object.convert(target="MESH")
        bm = edit(label)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0001)
        commit(bm, label)
        cut(obj, label, "Silver")


def grain_grid(obj, part):
    """Tessellate just the wood in the USD, before the final symmetry cut.

    Axial slices give long fibres across the front and the top. Use the same
    stock-space grain on either side of a joint and across every chamfer.
    No texture files, procedural renderer plugins or UV seams are needed.
    """
    bm = edit(obj)
    wood = {PALETTE.index(n) for n in ("Oak", "Maple", "Walnut")}
    if part == "beam":
        # The negative half will be replaced. Skip the hidden back of the cover.
        samples = [(1, np.arange(2.37, 140, 4.63)), (0, np.arange(0.31, 110, 1.27)),
                   (2, np.arange(-24.73, 50, 0.411))]
    elif part == "tenon":
        samples = [(0, np.arange(-57.17, 94, 3.8)), (1, np.arange(-41.1, 41, 1.09)),
                   (2, np.arange(-18.15, 18, 0.55))]
    else:
        bm.free()
        return
    for axis, offsets in samples:
        # Remove already sliced faces from the working set after each pass.
        normal = Vector(np.eye(3)[axis])
        faces = {f for f in bm.faces if f.material_index in wood and f.calc_area() > 0.5
                 and (part != "beam" or f.calc_center_median().z >= -25.1)}
        for offset in offsets:
            crossed = {f for f in faces if min(v.co[axis] for v in f.verts) < offset}
            faces -= crossed
            if not crossed:
                continue
            edges = {e for f in crossed for e in f.edges}
            verts = {v for e in edges for v in e.verts}
            res = bmesh.ops.bisect_plane(bm, geom=[*crossed, *edges, *verts], dist=1e-5,
                                         plane_co=normal*offset, plane_no=normal)
            faces.update(f for f in res["geom"] if isinstance(f, bmesh.types.BMFace)
                         and f.is_valid and f.material_index in wood
                         and f.calc_center_median()[axis] > offset)
    commit(bm, obj)


def timber_colors(obj, part):
    """Bake quarter-sawn growth rings and vessel streaks into displayColor."""
    mesh = obj.data
    verts = np.array([v.co[:] for v in mesh.vertices]) * 1000
    ids = np.array([p.material_index for p in mesh.polygons]).repeat(3)
    x, y, z = verts[np.array([v for p in mesh.polygons for v in p.vertices])].T
    if part == "beam":
        y = np.abs(y)
        along, across = y, x
    else:
        along, across = x, y
    # Offset the virtual pith. Wavy latewood bands grow closer on the end cut.
    radius = np.hypot(0.81*across + 51, z + 105)
    wave = 0.82*np.sin(along*0.053 + radius*0.147) + 0.21*np.sin(along*0.102 - radius*0.31)
    phase = (radius + wave)*1.41 + 0.92*np.sin(radius*0.75) + 0.31*np.cos(radius*2.26)
    late = (0.5 + 0.5*np.sin(phase))**7
    fleck = np.sin(phase*2.8 + np.sin(along*0.19)) * np.cos(radius*5.7 - along*0.09)
    tone = 0.061*np.sin(phase*0.31) + 0.055*np.sin(phase) - 0.28*late + 0.087*fleck
    colors = np.array([stock.MATERIALS[n][0] for n in PALETTE])[ids]
    for name, contrast in (("Oak", 1.0), ("Maple", 0.61), ("Walnut", 0.76)):
        mask = ids == PALETTE.index(name)
        colors[mask] *= 1 + contrast * tone[mask, None] * [0.8, 1.05, 1.35]
    colors = np.clip(colors, 0, 1).astype(np.float32)
    attr = mesh.color_attributes.new(name="displayColor", type="FLOAT_COLOR", domain="CORNER")
    rgba = np.column_stack((colors, np.ones(len(colors), dtype=np.float32)))
    attr.data.foreach_set("color", rgba.ravel())
    return colors


def symmetry(mesh):
    """Exact reflected vertices, triangle winding, material IDs and fibre colour."""
    xyz = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    mats = np.full(len(faces), -1)
    for i, sub in enumerate(UsdGeom.Subset.GetAllGeomSubsets(mesh)):
        mats[np.asarray(sub.GetIndicesAttr().Get())] = i
    color = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Get()
    rgb = np.asarray(color).reshape(-1, 3, 3) if color else None

    def order(points):
        return np.lexsort(points.T)

    flip = xyz * [1, -1, 1]
    a, b = order(xyz), order(flip)
    assert np.array_equal(xyz[a], flip[b])
    mirror = np.empty_like(a)
    mirror[a] = b
    assert len(np.unique(xyz, axis=0)) == len(xyz)

    def canonical(f, c):
        # Cyclically rotate vertices to keep the winding.
        idx = (np.argmin(f, axis=1)[:, None] + np.arange(3)) % 3
        rows = np.arange(len(f))[:, None]
        f = np.c_[f[rows, idx], mats]
        if c is not None:
            f = np.c_[f, c[rows, idx].reshape(-1, 9)]
        return f[order(f)]

    assert np.array_equal(canonical(faces, rgb),
                          canonical(mirror[faces[:, ::-1]], rgb[:, ::-1] if rgb is not None else None))
    print(f"  {mesh.GetPrim().GetName()}: {len(faces)} triangles, 0 reflection mismatches")


def bind_surfaces(stage, textured):
    """Keep linear RGB defaults for readers without primvar support."""
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdShade.Shader) or prim.GetAttribute("info:id").Get() != "UsdPreviewSurface":
            continue
        surface = UsdShade.Shader(prim)
        material = prim.GetParent()
        name = material.GetName()
        rgb, metal, rough, ir = stock.MATERIALS[name]
        material.CreateAttribute("ir_albedo", Sdf.ValueTypeNames.Float).Set(ir)
        assert np.allclose(surface.GetInput("diffuseColor").Get(), rgb)
        assert np.isclose(surface.GetInput("metallic").Get(), metal)
        assert np.isclose(surface.GetInput("roughness").Get(), rough)
        if textured and name in ("Oak", "Maple", "Walnut"):
            reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Grain"))
            reader.CreateIdAttr("UsdPrimvarReader_float3")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
            reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(rgb)
            out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
            surface.GetInput("diffuseColor").ConnectToSource(out)
        elif name == "Brush":
            surface.GetInput("ior").Set(1.0)
            surface.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            surface.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set((0, 0, 0))


def compact_palette(obj):
    # Single-material meshes (especially the optical seal) bind slot zero
    # in the Blender USD exporter even when all faces use a different slot.
    mesh = obj.data
    indices = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", indices)
    used, mapped = np.unique(indices, return_inverse=True)
    materials = [mesh.materials[i] for i in used]
    mesh.materials.clear()
    for mat in materials:
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", mapped.astype(np.int32))


def export(obj):
    for item in bpy.context.scene.objects:
        compact_palette(item)
    path = USD / (obj.name + ".usd")
    bpy.ops.wm.usd_export(
        filepath=str(path), selected_objects_only=False, export_animation=False,
        export_normals=True, export_mesh_colors=True, export_materials=True,
        generate_preview_surface=True, generate_materialx_network=False,
        export_textures_mode="KEEP", relative_paths=True, convert_orientation=False,
        root_prim_path="/Asset", meters_per_unit=1.0, export_lights=False, export_cameras=False,
    )
    stage = Usd.Stage.Open(str(path))
    assert stage.GetDefaultPrim().GetPath().pathString == "/Asset"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdGeom.GetStageUpAxis(stage) == "Z"
    textured = bool(obj.data.color_attributes)
    bind_surfaces(stage, textured)
    stage.GetRootLayer().Save()
    assert path.stat().st_size and not stage.GetRootLayer().GetExternalReferences()
    assert str(Path.home()) not in stage.GetRootLayer().ExportToString()
    verify_stage(stage, obj, path == stock.MORTISE_USD)
    print(f"{path.name}: {path.stat().st_size} bytes, Z up, metres, UsdPreviewSurface", flush=True)


def verify_stage(stage, obj, beam):
    found = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        name = prim.GetParent().GetName()
        found.add(name)
        data = bpy.data.objects[name].data
        vertices = np.empty(len(data.vertices)*3, dtype=np.float32)
        data.vertices.foreach_get("co", vertices)
        ids = np.empty(len(data.loops), dtype=np.int32)
        data.loops.foreach_get("vertex_index", ids)
        assert np.array_equal(mesh.GetPointsAttr().Get(), vertices.reshape(-1, 3))
        assert np.array_equal(mesh.GetFaceVertexIndicesAttr().Get(), ids)
        assert not prim.GetAppliedSchemas().count("PhysicsCollisionAPI")
        if beam:
            symmetry(mesh)
        if name == "OpticalBrush":
            assert np.isclose(vertices[::3].min(), 0.0248)
            assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim().GetName() == "Brush"
        if data.color_attributes:
            rgb = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor")
            assert rgb.GetInterpolation() == "faceVarying" and len(rgb.Get()) == len(ids)
    assert found == ({obj.name, "OpticalBrush"} if beam else {obj.name})


def bake(obj, symmetric=False):
    bm = edit(obj)
    if symmetric:
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                               dist=1e-5, plane_co=(0, 0, 0), plane_no=(0, 1, 0),
                               clear_inner=True, use_snap_center=True)
        for v in bm.verts:
            if abs(v.co.y) < 0.0002:
                v.co.y = 0.0
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0002)
    bmesh.ops.triangulate(bm, faces=list(bm.faces), ngon_method="BEAUTY")
    if symmetric:
        # Copy triangles, not just the vertex cloud. No asymmetric diagonals.
        bmesh.ops.mirror(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                         axis="Y", merge_dist=0.0002)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    for v in bm.verts:
        v.co *= 0.001
    commit(bm, obj)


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
            current = None
            for f in sorted(mesh.polygons, key=lambda f: f.material_index):
                if mesh.materials and f.material_index != current:
                    current = f.material_index
                    out.write(f"g {PALETTE[current]}\n")
                out.write("f %d %d %d\n" % tuple(i+1 for i in f.vertices))


def tactile():
    reset()
    touch = solid("f5_mortise_pos_y", stock.mortise_boxes(1))
    machine(touch, "touch")
    for v in touch.data.vertices:
        v.co *= 0.001
    touch.data.update()
    verify(touch, OBJ / "f5_mortise_pos_y.obj")
    touch.name = "f5_mortise_neg_y"
    for v in touch.data.vertices:
        v.co.y *= -1
    touch.data.flip_normals()
    touch.data.update()
    verify(touch, OBJ / "f5_mortise_neg_y.obj")


def model(part, name, parts, dress):
    reset()
    obj = solid(name, parts)
    machine(obj, part)
    dress(obj)
    plain = obj.data.copy()
    bake(obj, symmetric=part == "beam")
    verify(obj, OBJ / (name + ".obj"))
    if part in ("beam", "tenon"):
        obj.data = plain
        grain_grid(obj, part)
        bake(obj, symmetric=part == "beam")
        verify(obj)
        timber_colors(obj, part)
    if part == "beam":
        for brush in stock.brushes():
            seal = mesh_object("OpticalBrush", *stock.box_skin([brush]))
            assign(seal, "Brush")
            bake(seal, symmetric=True)
            verify(seal)
    return obj


def main():
    tactile()
    for args in [
        ("tenon", "f5_dovetail_tenon", stock.tenon_boxes(), dress_tenon),
        ("wedge", "f5_locking_wedge", stock.wedge_boxes(), dress_wedge),
        ("stand", "f5_staging_stand", stock.stand_boxes(), dress_stand),
        ("beam", stock.MORTISE_USD.stem, beam_stock(), dress_beam),
    ]:
        obj = model(*args)
        export(obj)
    # Compatibility for callers that still select a handed filename.
    for tag in ("pos_y", "neg_y"):
        alias = USD / f"f5_mortise_beam_{tag}.usd"
        shutil.copyfile(stock.MORTISE_USD, alias)
        assert alias.read_bytes() == stock.MORTISE_USD.read_bytes()
        print(f"{alias.name}: byte-identical to {stock.MORTISE_USD.name}")


if __name__ == "__main__":
    main()
