"""Build the C4 assembly in Blender 5.3.

    blender -b --factory-startup --python-exit-code 1 -P scripts/cad_c4_blender.py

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
    "Graphite": ((0.048, 0.060, 0.079), 0.63, 0.38),
    "Hardcoat": ((0.105, 0.135, 0.168), 0.76, 0.32),
    "Gasket": ((0.010, 0.014, 0.020), 0.03, 0.57),
    "BrushedAl": ((0.55, 0.61, 0.69), 0.83, 0.29),
    "Steel": ((0.64, 0.70, 0.76), 0.94, 0.19),
    "Chrome": ((0.87, 0.90, 0.94), 0.98, 0.09),
    "Bronze": ((0.79, 0.40, 0.105), 0.83, 0.24),
    "Vermilion": ((0.92, 0.052, 0.006), 0.58, 0.24),
    "Signal": ((1.00, 0.29, 0.022), 0.34, 0.27),
    "Teal": ((0.008, 0.47, 0.52), 0.48, 0.23),
    "Ceramic": ((0.84, 0.91, 0.94), 0.09, 0.28),
    "Sapphire": ((0.008, 0.062, 0.105), 0.32, 0.09),
    "Borosilicate": ((0.49, 0.895, 0.97), 0.0, 0.055),
    "Amber": ((0.93, 0.214, 0.003), 0.0, 0.075),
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
    if key in ("Sapphire", "Vermilion", "Teal"):
        ports["Coat Weight"].default_value = 0.38
        ports["Coat Roughness"].default_value = 0.12
    if key in ("Borosilicate", "Amber"):
        glass = key == "Borosilicate"
        ports["Transmission Weight"].default_value = 0.95 if glass else 0.68
        ports["IOR"].default_value = 1.474 if glass else 1.36
        # USD Preview Surface uses opacity for transmission.
        ports["Alpha"].default_value = 0.24 if glass else 0.87
        if not glass:
            ports["Emission Color"].default_value = (1.0, 0.20, 0.005, 1.0)
            ports["Emission Strength"].default_value = 0.13
    return mat


def emit(name, key, bm, center=(0, 0, 0), rot=(0, 0, 0), bevel=0.0, smooth=True):
    """Finish and validate each solid separately, before aggregation."""
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    if bevel:
        edges = [e for e in bm.edges if e.calc_face_angle(0) > 0.55]
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=3,
                        affect="EDGES", clamp_overlap=True)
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


def marking(text, key, xyz, size, rot=(0, 0, 0)):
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
    emit("Legend", key, bm, xyz, rot, smooth=False)


def grip(name, key, center, size, *, inlay=False):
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
    if inlay:
        # Mill the top pocket before applying the directional inlay.
        rim = [verts[i] for i in loops[-1]]
        for z in (hz, hz - 0.25):
            loop = list(range(len(verts), len(verts) + len(rim)))
            verts.extend((x*0.84, y*0.57, z) for x, y, _ in rim)
            faces.extend(bridge(loops[-1], loop))
            loops.append(loop)
    faces.extend([loops[0], loops[-1]])
    return solid(name, key, verts, faces, center=center, smooth=False)


def spring():
    """Exposed compression coil along X in the detent inspection window."""
    verts, faces, last = [], [], None
    for i in range(161):
        t = i / 160
        a = 2*PI * 8 * t
        radial = Vector((0, math.cos(a), math.sin(a)))
        center = Vector((-43.4 + 13.8*t, -94, 41)) + 3.6 * radial
        tangent = Vector((13.8/(16*PI), -3.6*math.sin(a), 3.6*math.cos(a))).normalized()
        normal = radial.cross(tangent)
        loop = []
        for j in range(10):
            b = 2*PI*j/10
            loop.append(len(verts))
            verts.append(center + 0.59*(math.cos(b)*radial + math.sin(b)*normal))
        if last is None:
            faces.append(loop)
        else:
            faces.extend(bridge(last, loop))
        last = loop
    faces.append(last)
    solid("CompressionSpring", "Chrome", verts, faces)


def guide():
    # Fence at the far end leaves 1 mm of runout at the 22 mm joint limit.
    box("SlideBed", "Graphite", (0, -95, 29), (50, 60, 4), 0.9)
    box("Anchor", "BrushedAl", (0, -68.5, 41), (50, 7, 20), 1.1)
    box("EndStop", "Hardcoat", (0, -123.5, 41), (40, 5, 20), 1.0)
    for x in (-12, 12):
        cylinder("GuideRail", "Chrome", (x, -96.5, 41), 3, 49, 0.1, FRONT)
        ring("Retainer", "BrushedAl", (x, -126.45, 41), 2.8, 4.5, 0.9, FRONT, 40)
        bolt((x, -126, 41), 2.65, FRONT)
    box("Scale", "Hardcoat", (22, -96.5, 40), (6, 49, 18), 0.6)
    for i in range(12):
        box("StrokeMark", "Signal" if i in (0, 11) else "Ceramic",
            (21.8, -90 - 2*i, 49.03), (4 if i % 5 == 0 else 2, 0.32, 0.06))
    # Spring and spherical cam follower, held in a windowed yoke.
    box("PlungerSeat", "Hardcoat", (-35, -94, 32.5), (24, 12, 3), 0.45)
    for x in (-45.5, -27.5):
        box("DetentYoke", "BrushedAl", (x, -94, 41.5), (3, 12, 15), 0.6)
        bolt((x, -94, 49), 1.3)
    cylinder("PreloadScrew", "Bronze", (-48.5, -94, 41), 4.4, 3, 0.4, SIDE, 6)
    cylinder("Plunger", "Steel", (-36.5, -94, 41), 1.8, 15, 0.15, SIDE)
    spring()
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=36, v_segments=18, radius=3.0)
    emit("BallDetent", "Chrome", bm, (-24, -94, 41))


def enclosure():
    # Foot, recessed thermal break, extrusion, seal and lid. The rear shoulder
    # ends at Y=55 above the foot so a hand centred at Y=75 can descend.
    box("Foot", "Hardcoat", (0, 0, 5), (160, 130, 10), 2.4)
    box("ThermalBreak", "Gasket", (0, -5, 11), (154, 115, 2), 0.7)
    box("c4_enclosure", "Graphite", (0, -5, 46), (156, 120, 68), 3.8)
    box("BottomRim", "BrushedAl", (0, -5, 82), (160, 120, 4), 1.0)
    box("Seal", "Gasket", (0, -5, 85.4), (156, 117, 2.8), 0.7)
    box("WitnessLine", "Teal", (0, -5, 87.2), (157, 118, 0.8), 0.28)
    box("Lid", "Hardcoat", (0, -5, 96.8), (160, 120, 18.4), 3.0)
    box("TopPanel", "Graphite", (0, -5, 106.6), (144, 104, 1.2), 0.5)
    for sign in (-1, 1):
        for y in (-47, 37):
            bolt((sign*65, y, 107.2), 3.25)
            box("CornerPost", "BrushedAl", (sign*79, y-5 if y < 0 else y+5, 46),
                (2, 21, 67.8), 0.85)
        for j in range(8):
            box("CoolingFin", "Hardcoat", (sign*79, -5, 23.5 + 6.4*j), (2, 74, 3), 0.7)
        for z in (20, 72):
            bolt((sign*68, -65, z), 2.9, FRONT)
        # Hasp keeper, pivot boss, and cantilevered toggle link either side
        # of the slide. Their front faces remain behind the finger sweep.
        box("Keeper", "BrushedAl", (sign*32, -66.5, 94.5), (16, 3, 13), 0.95)
        box("ToggleAnchor", "Hardcoat", (sign*39, -66.5, 64), (16, 3, 19), 1.0)
        box("ToggleLink", "Steel", (sign*35.5, -69, 79), (8, 2, 38),
            0.9, (0, -sign*math.atan2(7, 30), 0))
        for x, z in ((39, 64), (32, 94)):
            cylinder("CamPivot", "Bronze", (sign*x, -70.6, z), 4.6, 1.2, 0.4, FRONT)
            bolt((sign*x, -71.2, z), 2.3, FRONT)
    # Recessed optical inspection window with polished stepped retainers.
    ring("WindowBezel", "BrushedAl", (23, -5, 108.6), 27, 34, 2.8)
    ring("WindowSeal", "Gasket", (23, -5, 108.15), 24.8, 26.95, 1.9)
    ring("ARTrim", "Teal", (23, -5, 108.25), 23.8, 24.7, 2.1)
    cylinder("InspectionWindow", "Sapphire", (23, -5, 108.05), 23.75, 1.7, 0.55, n=96)
    for j in range(6):
        a = j*PI/3
        cylinder("SpannerHole", "Graphite", (23+30.5*math.cos(a), -5+30.5*math.sin(a), 109.97),
                 1.32, .06, n=24)
    # Top legends face the head camera on the -X side.
    label_rot = (0, 0, -PI/2)
    box("TypePlate", "Hardcoat", (-36, -5, 107.5), (41, 77, .6), .25)
    marking("C4", "Ceramic", (-29, 16, 107.84), 18, label_rot)
    marking("BIO  /  OPTICS", "Ceramic", (-43, -5, 107.84), 6.2, label_rot)
    box("StatusBand", "Teal", (-50, -5, 107.84), (1.2, 63, .08))
    for i in range(5):
        box("Index", "Signal" if i == 0 else "BrushedAl",
            (-29, -12-4.7*i, 107.84), (9, 2.4, 0.08), .02, (0, 0, .28))
    box("LatchBadge", "Gasket", (0, -65.5, 70), (43, 1, 14), 0.4)
    marking("RELEASE", "Ceramic", (0, -66.04, 70), 6.3, FRONT)
    box("BraceHeel", "BrushedAl", (0, 71, 48), (46, 32, 14), 1.6)
    for x in (-20, 20):
        bolt((x, 75, 55), 2.1)
    grip("c4_brace_handle", "Hardcoat", np.multiply(C4.BRACE_CENTER, 1000),
         np.multiply(C4.BRACE_SIZE, 1000))
    box("BraceIndex", "Teal", (0, 75, 99.05), (25, 2, .1), .04)
    guide()


def slider():
    grip("PullTab", "Vermilion", (0, 0, 0), np.multiply(C4.TAB_SIZE, 1000), inlay=True)
    chevron = [(-5, 2.7), (0, -.4), (5, 2.7), (5, .3), (0, -2.8), (-5, .3)]
    loops = [list(range(6)), list(range(6, 12))]
    solid("PullMark", "Ceramic", [(x, y, z) for z in (16.75, 16.95) for x, y in chevron],
          loops + bridge(*loops), smooth=False)
    box("Tenon", "Hardcoat", (0, 0, -21.5), (14, 14, 9), 0.65)
    box("c4_latch_slider", "BrushedAl", (0, 0, -34), (12, 16, 16), .6)
    # Square sliding bearing blocks with real axial bores. The inner
    # bronze bushes leave 0.1 mm radial running clearance to each rail.
    for x in (-12, 12):
        verts, faces, loops = [], [], []
        for radius, z in ((4.15, -8), (0, -8), (0, 8), (4.15, 8)):
            loop = []
            for i in range(32):
                a = 2*PI*i/32
                c, s = math.cos(a), math.sin(a)
                r = radius or min(6/max(1e-8, abs(c)), 8/max(1e-8, abs(s)))
                if not radius and i in (5, 11, 21, 27):
                    # Exact rectangular section at each corner.
                    c, s, r = math.copysign(6, c), math.copysign(8, s), 1
                loop.append(len(verts))
                verts.append((r*c, r*s, z))
            loops.append(loop)
        for i in range(4):
            faces.extend(bridge(loops[i-1], loops[i]))
        solid("LinearBearing", "Steel", verts, faces, center=(x, 0, -34), rot=FRONT, smooth=False)
        ring("Oilite", "Bronze", (x, 0, -34), 3.1, 4.12, 16.8, FRONT, 48)
        bolt((x, 0, -26), 2.15)
    # Hardened ramp at the nominal 9 mm displacement. Its ball and spring
    # illustrate the detent. The analytical joint law owns its entire force.
    section = [(-18, -9), (-19.4, -9), (-19.4, -4), (-20.85, 4),
               (-21, 5), (-20.85, 6), (-19.4, 7.5), (-19.4, 18), (-18, 18)]
    points = [(x, y, z) for z in (-38.5, -29.5) for x, y in section]
    n = len(section)
    loops = [list(range(n)), list(range(n, 2*n))]
    solid("DetentCam", "Steel", points, loops + bridge(*loops), bevel=0.18, smooth=False)


# Outside and inside of the bottle in corresponding pairs. The integer
# offsets move the six fracture seams by angular samples at each latitude.
# Keeping the *same* grid on the unbroken glass avoids any missing slivers.
WALL = [
    #  r,    z,    inner r, inner z, seam drift
    (0,      0,    0,       2.1,     0),
    (14.5,   0,    14.2,    2.1,     0),
    (15.7,   .2,   15.0,    2.3,     0),
    (16.55,  .85,  15.65,   2.8,     0),
    (16.92,  1.7,  15.93,   3.4,     0),
    (17,     2.6,  16,      4,       0),
    (17,    10,    16,     10,       2),
    (17,    22,    16,     22,      -2),
    (17,    25,    16,     25,       0),
    (17,    39,    16,     39,      -4),
    (17,    43,    16,     43,      -2),
    (17,    51,    16,     51,      -3),
    (17,    67,    16,     67,       3),
    (17,    70,    16,     70,       1),
    (17,    74,    16,     74,       2),
    (16.9,  75,    15.9,   75,       2),
    (16.5,  76,    15.5,   76,       2),
    (15.7,  77,    14.7,   77,       2),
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
    # chords the 17 mm radius by at most 0.024 mm.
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


def vial():
    glass()
    # Sealed fill with a rising wetting meniscus and an optical air gap.
    turned("AmberReagent", "Amber", (0, 0, 0), [
        (0, 2.2), (14, 2.2), (14.9, 2.45), (15.5, 2.95), (15.82, 3.5),
        (15.93, 4.2), (15.93, 53.2), (15.7, 52.9), (15.3, 52.55),
        (14.6, 52.22), (13.6, 52.1), (0, 52.1),
    ], n=120)
    turned("Crimp", "BrushedAl", (0, 0, 0), [
        (10.2, 84.6), (11.7, 84.6), (12.15, 85.3), (12.15, 86.3),
        (12.4, 86.9), (12.4, 93.9), (12.2, 94.5), (11.7, 94.9), (11.1, 95),
        (6.9, 95), (6.45, 94.65), (6.45, 93.8), (11.5, 93.8), (11.5, 86.4),
        (10.2, 85.8),
    ], n=96)
    cylinder("Septum", "Gasket", (0, 0, 91.65), 11.3, 4.3, 0.45, n=80)
    cylinder("SealDot", "Teal", (0, 0, 94.0), 6.36, 0.4, 0.16)
    ring("SeptumIndex", "Ceramic", (0, 0, 94.25), 3.55, 3.85, 0.1)
    for i in range(48):
        a = 2*PI*i/48
        box("CrimpFlute", "Steel", (12.44*math.cos(a), 12.44*math.sin(a), 90.05),
            (0.18, 0.52, 5.2), 0.08, (0, 0, a))
    # Vitreous enamel scale just inside the clear outer skin. 0.804 mL/mm.
    for i in range(1, 23):
        a = -2.10
        length = 4.2 if i % 5 == 0 else 2.2
        box("Graduation", "Ceramic", (16.81*math.cos(a), 16.81*math.sin(a), 2.6+2.4868*i),
            (0.065, length, 0.35), rot=(0, 0, a))


def pedestal():
    turned("AnodizedSeat", "Graphite", (0, 0, 0), [
        (0, 0), (22.9, 0), (24, 1.1), (24, 3.0), (23.5, 3.5),
        (22.9, 3.5), (22.9, 4.5), (23.5, 4.5), (24, 5), (24, 6.7),
        (22.7, 8), (20.1, 8), (20.1, 7.55), (18.2, 7.55), (18.2, 8), (0, 8),
    ], n=96)
    ring("TurnedEdge", "BrushedAl", (0, 0, 4), 22.95, 23.5, 0.85)
    ring("Locator", "Teal", (0, 0, 7.77), 18.3, 20.0, 0.44, n=96)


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
            for v in mesh.vertices:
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
    if name != "c4_vial_pedestal":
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
    # Preview Surface has no separate transmission input. Preserve a translucent
    # wall even with exporters that translate only Principled base colour.
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            shader = UsdShade.Shader(prim)
            if shader.GetIdAttr().Get() == "UsdPreviewSurface":
                key = prim.GetParent().GetName()
                if key in ("Borosilicate", "Amber"):
                    opacity = 0.24 if key == "Borosilicate" else 0.87
                    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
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
    extent = np.ptp(np.vstack(all_points), axis=0) * 1000
    total_volume = sum(volumes.values())
    if name == "c4_enclosure_base":
        case = np.vstack([pts for ob, pts in zip(objects, all_points)
                          if ob.name in ("Foot", "Lid", "WindowBezel")])
        assert np.allclose(np.ptp(case, axis=0), C4.CASE_SIZE, atol=1e-7)
    for part, size in (("PullTab", C4.TAB_SIZE), ("c4_brace_handle", C4.BRACE_SIZE)):
        if part in prim_meshes:
            assert np.allclose(np.ptp(prim_meshes[part].GetPointsAttr().Get(), axis=0), size, atol=1e-7)
    if name == "c4_glass_vial":
        assert np.allclose(extent, np.array([2*C4.VIAL_RADIUS]*2 + [C4.VIAL_HEIGHT])*1000)
    print(f"{name}: {len(objects)} solids, {extent.round(3)} mm, "
          f"0 non-manifold edges, {total_volume * 1e6:.5f} cm^3")
    return volumes


def main():
    USD.mkdir(parents=True, exist_ok=True)
    OBJ.mkdir(parents=True, exist_ok=True)
    export("c4_enclosure_base", enclosure)
    export("c4_latch_tab", slider)
    shell = export("c4_glass_vial", vial)["BorosilicateShell"]
    export("c4_vial_pedestal", pedestal)
    fragments = 0
    for i in range(6):
        name = f"c4_vial_shard_{i}"
        fragments += export(name, lambda i=i: glass(i))[name]
    assert math.isclose(fragments, shell, rel_tol=1e-7)


if __name__ == "__main__":
    main()
