"""Build the C4 assembly in Blender 5.3.

    /opt/homebrew/bin/blender --background --python scripts/cad_c4_blender.py

Dimensions below are millimetres. Only emit() converts to metres. Every part
is a closed solid. The same triangles go to USD and to the RGB vertex OBJ,
with all transforms baked in the corresponding Newton link frame.
"""

import math
import runpy
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from pxr import Sdf, Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[1]
C4 = SimpleNamespace(**runpy.run_path(str(ROOT / "roboexact/tasks/c4_overcenter_latch_vial/assets.py")))
USD = ROOT / "assets/usd"
OBJ = ROOT / "assets/meshes"
PI = math.pi
FRONT = (PI / 2, 0, 0)
SIDE = (0, PI / 2, 0)

# Linear RGB, metallic, roughness. All materials are self-contained Preview
# Surfaces so that a single USD can be referenced into a fresh stage.
FINISH = {
    "Ink": ((0.013, 0.023, 0.032), 0.05, 0.48),
    "Hardcoat": ((0.082, 0.125, 0.158), 0.61, 0.32),
    "Gasket": ((0.016, 0.020, 0.024), 0.0, 0.67),
    "BrushedAl": ((0.66, 0.706, 0.73), 0.78, 0.32),
    "Steel": ((0.52, 0.56, 0.58), 0.88, 0.24),
    "Satin": ((0.76, 0.762, 0.725), 0.53, 0.33),
    "Chrome": ((0.84, 0.865, 0.89), 0.96, 0.14),
    "Bronze": ((0.73, 0.36, 0.11), 0.82, 0.25),
    "Crimson": ((0.68, 0.012, 0.025), 0.04, 0.39),
    "Caution": ((1.0, 0.54, 0.018), 0.18, 0.34),
    "Porcelain": ((0.935, 0.93, 0.88), 0.04, 0.38),
    "Borosilicate": ((0.73, 0.905, 0.946), 0.0, 0.045),
    "Reagent": (C4.REAGENTS["Amber"], 0.0, 0.085),
    "Lacquer": (C4.REAGENTS["Amber"], 0.17, 0.24),
}


def material(key):
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    rgb, metal, rough = FINISH[key]
    mat = bpy.data.materials.new(key)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    ports = bsdf.inputs
    ports["Base Color"].default_value = (*rgb, 1)
    ports["Metallic"].default_value = metal
    ports["Roughness"].default_value = rough
    if key in ("Lacquer", "Porcelain"):
        ports["Coat Weight"].default_value = 0.35
        ports["Coat Roughness"].default_value = 0.16
    if key in ("Borosilicate", "Reagent"):
        glass = key == "Borosilicate"
        ports["Transmission Weight"].default_value = 0.97 if glass else 0.40
        ports["IOR"].default_value = 1.474 if glass else 1.36
    return mat


def emit(name, key, bm, center=(0, 0, 0), rot=(0, 0, 0), bevel=0.0, smooth=True, wrap=None):
    """Finish and validate each solid separately, before aggregation."""
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    if bevel:
        edges = [e for e in bm.edges if e.calc_face_angle(0) > 0.55]
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=3,
                        affect="EDGES", clamp_overlap=True)
    if wrap is not None:
        # Orient the disconnected glyphs while planar. Tessellate long
        # strokes before bending so their chords stay above the enamel.
        angle, radius = wrap
        for _ in range(3):
            edges = [e for e in bm.edges if abs(e.verts[0].co.x - e.verts[1].co.x) > .9]
            if not edges:
                break
            bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
        for v in bm.verts:
            x, y, z = v.co
            a = angle + x / radius
            v.co = ((radius + z)*math.cos(a), (radius + z)*math.sin(a), y)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bmesh.ops.transform(bm, verts=list(bm.verts),
                        matrix=Matrix.Scale(0.001, 4) @ Matrix.Translation(center)
                        @ Euler(rot).to_matrix().to_4x4())
    bm.normal_update()
    bad = sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
    volume = bm.calc_volume(signed=True)
    if bad or volume <= 0 or any(f.calc_area() == 0 for f in bm.faces):
        raise ValueError(f"{name} has {bad} invalid edges, volume {volume}, or a degenerate triangle")
    for face in bm.faces:
        face.smooth = smooth
    for edge in bm.edges:
        edge.smooth = edge.calc_face_angle(0) < math.radians(36)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material(key))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def solid(name, key, points, faces, **kwargs):
    bm = bmesh.new()
    verts = [bm.verts.new(p) for p in points]
    for face in faces:
        bm.faces.new([verts[i] for i in face])
    return emit(name, key, bm, **kwargs)


def box(name, key, center, size, bevel=0.0, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=Vector(size), verts=list(bm.verts))
    return emit(name, key, bm, center, rot, bevel, smooth=False)


def cylinder(name, key, center, r, height, bevel=0.0, rot=(0, 0, 0), n=48):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=n, radius1=r, radius2=r, depth=height)
    return emit(name, key, bm, center, rot, bevel)


def bridge(a, b):
    """Join two cyclic rings of equal length, allowing collapsed poles."""
    faces = []
    for i in range(len(a)):
        ids = (a[i-1], a[i], b[i], b[i-1])
        faces.append(list(dict.fromkeys(ids)))
    return faces


def turned(name, key, center, profile, rot=(0, 0, 0), n=80):
    """Lathe an annulus or a solid from a radial/axial section."""
    verts, faces, loops = [], [], []
    for radius, z in profile:
        if radius == 0:
            loops.append([len(verts)] * n)
            verts.append((0, 0, z))
        else:
            loops.append(list(range(len(verts), len(verts) + n)))
            for j in range(n):
                a = 2 * PI * j / n
                verts.append((radius * math.cos(a), radius * math.sin(a), z))
    for j in range(0 if profile[0][0] else 1, len(loops)):
        faces.extend(bridge(loops[j-1], loops[j]))
    return solid(name, key, verts, faces, center=center, rot=rot)


def ring(name, key, center, inner, outer, height, rot=(0, 0, 0), n=80):
    b = min(0.25, height / 4, (outer - inner) / 4)
    h = height / 2
    return turned(name, key, center, [
        (inner+b, -h), (outer-b, -h), (outer, -h+b), (outer, h-b),
        (outer-b, h), (inner+b, h), (inner, h-b), (inner, -h+b),
    ], rot, n)


def bolt(xyz, r=2.4, rot=(0, 0, 0)):
    """Low hex socket head with an actual recessed drive."""
    # Bridge a six-sided floor and rim to the circular outside.
    verts, faces, loops = [], [], []
    for radius, z, hexagon in [(1, 0, False), (1, .31, False), (.88, .44, False),
                                (.48, .44, True), (.48, .12, True)]:
        loop = []
        for j in range(24):
            a = 2 * PI * j / 24
            rad = radius * r
            if hexagon:
                rad *= math.cos(PI/6) / math.cos(a % (PI/3) - PI/6)
            loop.append(len(verts))
            verts.append((rad * math.cos(a), rad * math.sin(a), z * r))
        if loops:
            faces.extend(bridge(loops[-1], loop))
        loops.append(loop)
    faces.extend([loops[0], loops[-1]])
    solid("SocketHead", "Steel", verts, faces, center=xyz, rot=rot, smooth=False)


def marking(text, key, xyz, size, rot=(0, 0, 0), *, wrap=None):
    """Thin pad-printed type, baked to geometry without a font dependency."""
    curve = bpy.data.curves.new("Legend", "FONT")
    curve.body = text
    curve.size = size
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.extrude = 0.025
    curve.resolution_u = 4
    tmp = bpy.data.objects.new("Print", curve)
    bpy.context.collection.objects.link(tmp)
    obj = tmp.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    bm.from_mesh(obj.to_mesh())
    obj.to_mesh_clear()
    bpy.data.objects.remove(tmp, do_unlink=True)
    bpy.data.curves.remove(curve)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0001)
    emit("Legend", key, bm, xyz, rot, smooth=False, wrap=wrap)


def grip(name, key, center, size):
    """Four 1.2 mm lands on each jaw face, standing 0.65 mm above the field.

    The central V index is 1.05 mm below the land. All features are cut
    inward, so both the gauge width and the touch surface are unambiguous.
    """
    hx, hy, hz = np.array(size) / 2
    profile = [(-hz, 1.15), (-hz + 1.15, 0), (-hz + 3, 0), (-hz + 4, .65)]
    for z in (-6, -2, 2, 6):
        if z == 2:
            profile += [(-.65, .65), (0, 1.05), (.65, .65)]
        profile += [(z-1.15, .65), (z-.60, 0), (z+.60, 0), (z+1.15, .65)]
    profile += [(hz-4, .65), (hz-3, 0), (hz-1.15, 0), (hz, 1.15)]
    verts, faces, loops = [], [], []
    for z, cut in profile:
        x = hx - cut
        y = hy - max(0, abs(z) - hz + 1.15)
        loop = []
        for corner, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for i in range(5):
                a = PI/2 * (corner + i/4)
                loop.append(len(verts))
                verts.append((sx*(x-1.35) + 1.35*math.cos(a),
                              sy*(y-1.35) + 1.35*math.sin(a), z))
        if loops:
            faces.extend(bridge(loops[-1], loop))
        loops.append(loop)
    faces.extend([loops[0], loops[-1]])
    return solid(name, key, verts, faces, center=center, smooth=False)


def prism(name, key, section, low, high, **kwargs):
    n = len(section)
    loops = [list(range(n)), list(range(n, 2*n))]
    points = [(x, y, z) for z in (low, high) for x, y in section]
    return solid(name, key, points, loops + bridge(*loops), smooth=False, **kwargs)


def hazard(side):
    """Sunken diagonal enamel in a machined two-rail bezel."""
    x = side * 28
    box("BezelBed", "Ink", (x, -32, 107.6), (10, 56, 1.2), .35)
    for edge in (-1, 1):
        box("BezelEdge", "Steel", (x + edge*4.5, -32, 108.9), (1, 55, 1.4), .24)
        box("BezelEnd", "Steel", (x, -32 + edge*25.5, 108.9), (7.95, 4, 1.4), .24)
    # Alternate black lands and gold infill, 0.25 mm below the lands.
    for i in range(10):
        y = -55.25 + 4.35*i
        band = [(x + side*dx, y + drift + dy)
                for dx, drift, dy in ((-3.94, 0, 0), (3.94, 3, 0),
                                      (3.94, 3, 4.3), (-3.94, 0, 4.3))]
        prism("Engraving", "Caution" if i%2 == 0 else "Ink", band,
              108.2, 109.15 if i%2 == 0 else 109.4, bevel=.07)


def guide():
    # Rails in an open well, with the mouths of the two guides flush at
    # the front. The bushings keep 0.5 mm axial clearance at full stroke.
    box("SlideBed", "Hardcoat", (0, -31.5, 55), (43.8, 64.8, 2), .65)
    for side in (-1, 1):
        x = side * 12
        box("RailPost", "Steel", (x, -62.5, 70), (12, 5, 28), .8)
        box("RearPost", "Hardcoat", (x, -1, 70), (13, 4, 28), .8)
        cylinder("GuideRail", "Chrome", (x, -31.5, 75), 3, 57, .1, FRONT)
        bolt((x, -62.4, 84), 1.7)
        bolt((x, -1, 84), 1.6)
        box("TravelScale", "BrushedAl", (side*20, -32, 71), (3.5, 55, 30), .55)
        for i in range(20):
            box("StrokeMark", "Crimson" if i in (0, 19) else "Ink",
                (side*19.75, -14 - 2*i, 86.045), (2.3 if i%5 == 0 else 1.25, .36, .09))
        hazard(side)
    box("EndWall", "Hardcoat", (0, 28, 80.5), (44, 54, 53), 1.5)
    box("Keeper", "Steel", (0, 27.5, 108.4), (44, 52.8, 2.8), 1.0)
    marking("LATCH", "Ink", (0, 25, 109.835), 7)
    for y in (10, 16):
        prism("PullArrow", "Crimson", [(-8, y+3), (0, y-1), (8, y+3),
                                       (8, y), (0, y-4), (-8, y)], 109.8, 109.86)


def brace():
    center = np.multiply(C4.BRACE_CENTER, 1000)
    box("BraceHeel", "Steel", (0, 70, 48), (46, 30, 14), 1.4)
    grip("c4_brace_handle", "Hardcoat", center, np.multiply(C4.BRACE_SIZE, 1000))
    for side in (-1, 1):
        box("BraceWeb", "Steel", center + (0, side*13.75, 0), (28, 5.5, 36), .65)
        box("StopLip" if side < 0 else "ReturnLip", "BrushedAl",
            center + (0, side*C4.BRACE_STOP_OFFSET*1000, 0),
            np.multiply(C4.BRACE_STOP_SIZE, 1000), .8)
        bolt((side*20, 75, 55), 1.7)
    marking("HOLD", "Porcelain", (0, 75, 99.04), 7, (0, 0, PI))
    for x in (-12.5, 12.5):
        box("HoldIndex", "Caution", (x, 75, 99.05), (1.1, 12, .1), .035)


def lid(side):
    """Two removable satin covers with a longitudinal brushed finish."""
    x = side*51
    box("InstrumentCheek", "BrushedAl", (x, -4.5, 72), (58, 117, 36), 2.8)
    box("FrontEscutcheon", "Hardcoat", (x, -63.8, 72), (55, 1.6, 31), .75)
    for k in range(4):
        box("Intake", "Ink", (x, -64.65, 64 + k*5.3), (34, .1, 2.7), .04)
        box("IntakeEdge", "Steel", (x, -64.8, 65.5 + k*5.3), (33.6, .4, .30), .09)
    box("Seal", "Gasket", (x, -5, 91), (56.5, 117, 2), .55)
    box("Lid", "Satin", (x, -5, 99.5), (58, 120, 15), 2.5)
    for y in (-55, 45):
        for px in (38, 70):
            bolt((side*px, y, 107), 2.65)
    if side < 0:
        facing = (0, 0, -PI/2)
        box("Nameplate", "Hardcoat", (-54, -5, 107.55), (38, 85, 1.1), .5)
        box("Accent", "Crimson", (-39.5, -5, 108.16), (1.7, 74, .12), .04)
        marking("RX   04", "Porcelain", (-49, 5, 108.14), 13, facing)
        marking("REAGENT  ANALYZER", "Porcelain", (-59, -4, 108.14), 5.6, facing)
        marking("S / N   0426", "BrushedAl", (-66, 17, 108.14), 4, facing)
        for i, width in enumerate((1, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 1, 1, 2, 1, 2, 1, 1)):
            box("Serial", "Porcelain", (-66, -6 - 2*i, 108.15), (4.5, .58*width, .1))
    else:
        box("VentWell", "Ink", (55, -6, 107.3), (36, 82, .60), .27)
        for i in range(16):
            box("Louver", "Steel", (55, -43.5+5*i, 108.75), (35.5, 3.3, 2.3), .82)
        for px in (36, 74):
            box("GrilleFrame", "BrushedAl", (px, -6, 108.5), (2, 82, 3), .6)


def enclosure():
    for side in (-1, 1):
        for y in (-51, 51):
            box("RubberFoot", "Gasket", (side*65, y, 1.5), (22, 20, 3), 1.0)
    box("Foot", "Hardcoat", (0, 0, 6.5), (160, 130, 7), 2.2)
    box("ThermalBreak", "Gasket", (0, -5, 11), (154, 116, 2), .65)
    box("c4_enclosure", "BrushedAl", (0, -4.5, 31.5), (156, 117, 39), 3)
    box("PartingLine", "Hardcoat", (0, -5, 52.5), (160, 120, 3), .95)
    for side in (-1, 1):
        for y in (-50, 40):
            box("CornerPost", "Steel", (side*79, y, 31.5), (2, 19.5, 38), .88)
        for j in range(6):
            box("VentSlot", "Hardcoat", (side*78.3, -5, 19 + 5*j), (.6, 67, 2.45), .28)
        for z in (20, 43):
            bolt((side*67, -63, z), 2.9, FRONT)
        lid(side)
    box("ServicePanel", "Steel", (0, -63.8, 31.5), (108, 1.6, 26), .7)
    marking("CARTRIDGE    /    04", "Ink", (0, -64.64, 31.5), 6, FRONT)
    for x in (-41, 41):
        box("ServiceIndex", "Crimson", (x, -64.7, 31.5), (2, .2, 16), .08)
    guide()
    brace()


def slider():
    # The polymer lands are the 18 mm pinch gauge. All metal fits between them.
    box("PullTab", "BrushedAl", (0, .1, -.04), (16, 21.8, 33.92), 1.55)
    for side in (-1, 1):
        box("GripInset", "Hardcoat", (side*8.15, 0, 0), (.30, 18, 27), .14)
        for i in range(-3, 4):
            box("SafetyRib", "Crimson", (side*8.65, 0, 3.7*i), (.7, 17.5, 2.35), .32)
    box("PullBadge", "Crimson", (0, -10.875, 0), (12.7, .15, 26), .055)
    marking("PULL", "Porcelain", (0, -10.975, 0), 4, FRONT)
    for y in (-3.5, 3.5):
        prism("PullMark", "Crimson", [(-5.5, y+3), (0, y-.25), (5.5, y+3),
                                      (5.5, y-.1), (0, y-3.4), (-5.5, y-.1)], 16.92, 17)
    box("Drawbar", "Steel", (0, 40, 0), (10, 58, 9), .85)
    box("c4_latch_slider", "Hardcoat", (0, 76, 0), (12, 14, 12), .85)
    for x in (-12, 12):
        ring("LinearBearing", "Steel", (x, 76, 0), 4.12, 6, 14, FRONT, 64)
        ring("Oilite", "Bronze", (x, 76, 0), 3.12, 4.10, 15, FRONT, 64)
    bolt((0, 76, 6), 2.45)


# Outside and inside of the bottle in corresponding pairs. The integer
# offsets move the six fracture seams by angular samples at each latitude.
# Keeping the *same* grid on the unbroken glass avoids any missing slivers.
WALL = [
    #  r,    z,    inner r, inner z, seam drift
    (0,      0,    0,       2.1,     0),
    (13.5,   0,    13.2,    2.1,     0),
    (14.7,   .2,   14.0,    2.3,     0),
    (15.55,  .85,  14.6,    2.8,     0),
    (15.92,  1.7,  14.77,   3.4,     0),
    (16,     2.6,  14.8,    4,       0),
    (16,     5,    14.8,    5,       0),
    (15.82,  6,    14.8,    6,       1),
    (15.82, 10,    14.8,   10,       2),
    (15.82, 22,    14.8,   22,      -2),
    (15.82, 25,    14.8,   25,       0),
    (15.82, 39,    14.8,   39,      -4),
    (15.82, 43,    14.8,   43,      -2),
    (15.82, 46.8,  14.8,   46.8,    -3),
    (15.82, 67,    14.8,   67,       3),
    (15.82, 70,    14.8,   70,       1),
    (16,    71,    14.9,   71,       1),
    (16,    74,    15,     74,       2),
    (15.9,  75,    14.9,   75,       2),
    (15.5,  76,    14.5,   76,       2),
    (14.7,  77,    13.7,   77,       2),
    (11.0,  80.5,  10,     80.5,     0),
    (10.2,  81.7,  9.2,    81.7,     0),
    (10,    83,    9,      83,       0),
    (10,    86,    9,      86,      -1),
    (11.3,  86.6,  9,      86.6,    -1),
    (11.3,  89,    9,      89,      -1),
    (10.9,  89.4,  9.3,    89.4,    -1),
]


def glass(shard=None):
    n = 120
    # All pieces share the vial frame and tile the complete shell.
    cuts = (0, 18, 41, 57, 79, 105, n)
    full = shard is None
    lo, hi = (0, n) if full else cuts[shard:shard+2]
    verts, faces, rings = [], [], []
    # Limit drift to one sample per row. Even the longest diagonal then
    # chords the 16 mm radius by at most 0.024 mm.
    rows = [WALL[0]]
    for a, b in pairwise(WALL):
        subdivisions = max(1, abs(b[4] - a[4]))
        for step in range(1, subdivisions+1):
            rows.append(tuple(x + (y-x)*step/subdivisions for x, y in zip(a, b)))
    for k, (r, z, ri, zi, offset) in enumerate(rows):
        row = []
        for radius, height in ((r, z), (ri, zi)):
            if k == 0:
                row.append([len(verts)] * (hi-lo+1))
                verts.append((0, 0, height))
                continue
            ids = []
            for j in range(lo, hi + (0 if full else 1)):
                a = ((j + offset) % n)*2*PI/n
                ids.append(len(verts))
                verts.append((radius*math.cos(a), radius*math.sin(a), height))
            if full:
                ids.append(ids[0])
            row.append(ids)
        if rings:
            for prev, cur in zip(rings[-1], row):
                faces.extend(bridge(prev, cur)[1:])
            if not full:
                for j in (0, -1):
                    faces.append([rings[-1][0][j], row[0][j], row[1][j], rings[-1][1][j]])
        rings.append(row)
    faces.extend(bridge(*rings[-1])[1:])
    name = "BorosilicateShell" if full else f"c4_vial_shard_{shard}"
    # Prescribe the same diagonal on both sides of each non-planar fracture.
    triangles = []
    for face in faces:
        triangles.append(face[:3])
        if len(face) == 4:
            triangles.append([face[0], face[2], face[3]])
    return solid(name, "Borosilicate", verts, triangles)


def enamel(name, key, angle, z, width, height, r0=15.825, r1=15.89):
    """A cylindrical strip of enamel, within the 32 mm heel envelope."""
    count = math.ceil(width / 0.9)
    verts, faces, last = [], [], None
    for i in range(count+1):
        a = angle + width*(i/count-.5)/r0
        loop = list(range(len(verts), len(verts)+4))
        for r, h in ((r0, -1), (r1, -1), (r1, 1), (r0, 1)):
            verts.append((r*math.cos(a), r*math.sin(a), z + h*height/2))
        if last is None:
            faces.append(loop)
        else:
            faces.extend(bridge(last, loop))
        last = loop
    faces.append(last)
    solid(name, key, verts, faces)


def vial():
    glass()
    # A wetting meniscus and air gap keep the inner and outer surfaces distinct.
    turned("Liquid", "Reagent", (0, 0, 0), [
        (0, 2.2), (13.1, 2.2), (13.9, 2.45), (14.46, 2.95), (14.64, 3.5),
        (14.70, 4.2), (14.70, 46.8), (14.45, 46.48), (14, 46.26),
        (13.4, 46.15), (12.6, 46.1), (0, 46.1),
    ], n=120)
    turned("Crimp", "BrushedAl", (0, 0, 0), [
        (10.2, 84.6), (11.7, 84.6), (12.15, 85.3), (12.15, 86.3),
        (12.4, 86.9), (12.4, 93.9), (12.2, 94.5), (11.7, 94.9), (11.1, 95),
        (6.9, 95), (6.45, 94.65), (6.45, 93.8), (11.5, 93.8), (11.5, 86.4),
        (10.2, 85.8),
    ], n=96)
    cylinder("Septum", "Gasket", (0, 0, 91.65), 11.3, 4.3, .45, n=80)
    cylinder("Seal", "Lacquer", (0, 0, 94.2), 6.36, .8, .2)
    ring("SeptumIndex", "Porcelain", (0, 0, 94.65), 3.55, 3.85, .1)
    for i in range(40):
        a = 2*PI*i/40
        box("CrimpFlute", "Steel", (12.48*math.cos(a), 12.48*math.sin(a), 90.25),
            (.20, .47, 5.2), .085, (0, 0, a))
    angle = -2.40
    enamel("VialLabel", "Porcelain", angle, 31, 32, 20)
    enamel("VialCode", "Lacquer", angle, 38.5, 31.8, 3.8, 15.90, 15.96)
    marking("30 mL", "Ink", (0, 0, 32.6), 5.4, wrap=(angle, 15.96))
    marking("LOT  04", "Ink", (0, 0, 26), 3.25, wrap=(angle, 15.96))
    for i in range(1, 21):
        length = 5.5 if i%5 == 0 else 2.8
        enamel("Graduation", "Porcelain", -.76, 2.3+2.94*i, length, .47)


def tray():
    # A single flat top. Two shallow side reveals stay below the seating plane.
    x, y, h = np.multiply(C4.TRAY_SIZE, 1000)
    box("TraySole", "Steel", (0, 0, .55), (x-.3, y-.3, 1.1), .47)
    box("EdgeReveal", "Hardcoat", (0, 0, 1.35), (x-.9, y-.9, .5), .19)
    box("DripTray", "BrushedAl", (0, 0, (h+1.6)/2), (x, y, h-1.6), .95)


def write_obj(path, objects):
    # Keep vertex identities at assembly seams. No external MTL or texture paths.
    start = 1
    with path.open("w", encoding="ascii") as out:
        out.write(f"# metres, Z up, linear vertex RGB\no {path.stem}\n")
        for obj in objects:
            mesh = obj.data
            color = FINISH[mesh.materials[0].name][0]
            out.write(f"# {obj.name}\n")
            rgb = " ".join(f"{value:g}" for value in color)
            # Opaque RGB renderers cannot see through the glass. Carry the
            # reagent tint onto the outer wall up to the meniscus in OBJ.
            for v in mesh.vertices:
                if obj.name == "BorosilicateShell":
                    key = "Reagent" if .0025 < v.co.z < .04681 else "Borosilicate"
                    rgb = " ".join(f"{value:g}" for value in FINISH[key][0])
                out.write(f"v {v.co.x:.10f} {v.co.y:.10f} {v.co.z:.10f} {rgb}\n")
            for face in mesh.polygons:
                a, b, c = face.vertices
                out.write(f"f {a+start} {b+start} {c+start}\n")
            start += len(mesh.vertices)


def export(name, build):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1
    build()
    bpy.context.view_layer.update()
    objects = list(scene.objects)
    write_obj(OBJ / f"{name}.obj", objects)
    path = USD / f"{name}.usd"
    bpy.ops.wm.usd_export(
        filepath=str(path), selected_objects_only=False, export_animation=False,
        export_normals=True, export_uvmaps=True, export_materials=True,
        generate_preview_surface=True, generate_materialx_network=False,
        export_textures_mode="KEEP", relative_paths=True, convert_orientation=False,
        root_prim_path="/Asset", meters_per_unit=1.0, export_lights=False, export_cameras=False,
    )
    stage = Usd.Stage.Open(str(path))
    assert str(stage.GetDefaultPrim().GetPath()) == "/Asset"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z"
    # Author the clear wall and per-instance liquid/cap/label colour options.
    shaders = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            shader = UsdShade.Shader(prim)
            if shader.GetIdAttr().Get() == "UsdPreviewSurface":
                key = prim.GetParent().GetName()
                shaders[key] = shader
                if key in ("Borosilicate", "Reagent"):
                    glass_wall = key == "Borosilicate"
                    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(.25 if glass_wall else .89)
                    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.474 if glass_wall else 1.36)
    assert set(shaders) == {obj.data.materials[0].name for obj in objects}, set(shaders)
    if name == "c4_glass_vial":
        variants = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("reagent")
        colors = [shaders[key].GetInput("diffuseColor") for key in ("Reagent", "Lacquer")]
        for port in colors:
            port.GetAttr().Clear()
        for fill, color in C4.REAGENTS.items():
            variants.AddVariant(fill)
            variants.SetVariantSelection(fill)
            with variants.GetVariantEditContext():
                for port in colors:
                    port.Set(color)
            assert all(np.allclose(port.Get(), color) for port in colors)
        variants.SetVariantSelection("Amber")
    stage.GetRootLayer().Save()
    # Recheck the published triangle buffers, including transforms and scale.
    prim_meshes = {p.GetParent().GetName(): UsdGeom.Mesh(p)
                   for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    assert len(prim_meshes) == len(objects), (name, list(prim_meshes)[:4])
    volumes = {}
    all_points = []
    for obj in objects:
        mesh = prim_meshes[obj.name.replace(".", "_")]
        points = np.array(mesh.GetPointsAttr().Get())
        assert np.allclose(points, [tuple(v.co) for v in obj.data.vertices], atol=1e-8, rtol=0)
        assert np.array_equal(np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
                              [tuple(f.vertices) for f in obj.data.polygons])
        all_points.append(points)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        volumes[obj.name] = bm.calc_volume(signed=True)
        bm.free()
    points = np.vstack(all_points)
    extent = np.ptp(points, axis=0) * 1000
    total_volume = sum(volumes.values())

    def group(*prefixes):
        return np.vstack([pts for ob, pts in zip(objects, all_points) if ob.name.startswith(prefixes)])

    def bounds(points, center, size):
        target = np.asarray(center) + np.array([[-.5], [.5]]) * size
        actual = np.stack([points.min(axis=0), points.max(axis=0)])
        assert np.allclose(actual, target, rtol=0, atol=1e-7), (name, actual, target)

    if name == "c4_enclosure_base":
        bounds(group("RubberFoot", "Foot", "GrilleFrame"), (0, 0, .055), C4.CASE_SIZE)
        bounds(group("c4_brace_handle"), C4.BRACE_CENTER, C4.BRACE_SIZE)
        bounds(group("StopLip"), np.subtract(C4.BRACE_CENTER, (0, C4.BRACE_STOP_OFFSET, 0)),
               C4.BRACE_STOP_SIZE)
        assert points[:, 1].min() >= -.0650001
    elif name == "c4_latch_tab":
        bounds(group("Pull", "SafetyRib", "Legend"), (0, 0, 0), C4.TAB_SIZE)
        assert points[:, 1].min() + C4.TAB_CENTER[1] + C4.CASE_ORIGIN[1] >= -.025
        assert group("Oilite")[:, 1].min() + C4.TAB_CENTER[1] - C4.TRAVEL > -.060
    elif name == "c4_glass_vial":
        bounds(points, (0, 0, C4.VIAL_HEIGHT/2), [2*C4.VIAL_RADIUS]*2 + [C4.VIAL_HEIGHT])
        assert np.linalg.norm(points[:, :2], axis=1).max() <= C4.VIAL_RADIUS + 1e-7
    elif name == "c4_vial_tray":
        bounds(points, (0, 0, C4.TRAY_HEIGHT/2), C4.TRAY_SIZE)
    print(f"{name}: {len(objects)} solids, {extent.round(3)} mm, "
          f"0 non-manifold edges, {total_volume * 1e6:.5f} cm^3")
    return volumes


def verify_rack():
    """Check the cylindrical envelopes and measured front planes at reset."""
    origin = C4.CASE_ORIGIN
    case_front = origin[1] - C4.CASE_SIZE[1]/2
    tab_front = origin[1] + C4.TAB_CENTER[1] - C4.TAB_SIZE[1]/2
    reference = C4.housing_back_y_m(C4.CLEARANCE_TRAVEL)
    for level, gap in enumerate((16, 12, 9), 1):
        positions = C4.vial_positions_m(gap)
        assert positions.shape == (6, 3)
        xy = positions[:, :2]
        i, j = np.triu_indices(6, 1)
        air = np.linalg.norm(xy[i] - xy[j], axis=1) - 2*C4.VIAL_RADIUS
        front = xy[:, 1].max() + C4.VIAL_RADIUS
        assert air.min() > 0 and front < min(tab_front, case_front)
        assert np.isclose(reference - front, gap * .001)
        assert C4.housing_back_y_m(C4.TRAVEL) < front
        assert np.all(np.abs(xy - xy.mean(axis=0)) + C4.VIAL_RADIUS < np.array(C4.TRAY_SIZE[:2])/2)
        assert np.allclose(positions[:, 2], origin[2] + C4.TRAY_HEIGHT)
        print(f"L{level}: 15 vial pairs, min air {1000*air.min():.1f} mm, "
              f"case {1000*(case_front-front):.1f} mm, tab {1000*(tab_front-front):.1f} mm")


def main():
    USD.mkdir(parents=True, exist_ok=True)
    OBJ.mkdir(parents=True, exist_ok=True)
    export("c4_enclosure_base", enclosure)
    export("c4_latch_tab", slider)
    shell = export("c4_glass_vial", vial)["BorosilicateShell"]
    export("c4_vial_tray", tray)
    legacy = USD / "c4_vial_pedestal.usd"
    if not legacy.is_symlink() or legacy.readlink() != Path("c4_vial_tray.usd"):
        legacy.unlink(missing_ok=True)
        legacy.symlink_to("c4_vial_tray.usd")
    fragments = 0
    for i in range(6):
        name = f"c4_vial_shard_{i}"
        fragments += export(name, lambda i=i: glass(i))[name]
    assert math.isclose(fragments, shell, rel_tol=1e-7)
    verify_rack()


if __name__ == "__main__":
    main()
