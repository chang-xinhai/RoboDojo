"""F1 enclosed blind hex-bolt fixture. Run blender --background --python scripts/cad_f1_blender.py.

Construction is in mm to keep CSG well conditioned. Bake to Z-up metres exactly
once. Origin of the fairing is the centre height of the painted face. The two boss
origins are their mounting faces. The stud's free end is along local +Z.
"""

from math import cos, pi, sin, sqrt
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[1] / "assets"
USD, OBJ = ROOT / "usd", ROOT / "meshes"
TAU = 2 * pi

# Linear light. Every finish is a self-contained Preview Surface, including the
# strand pattern on the hose. There are no external images to relocate.
FINISHES = {
    "Rosso": ((0.48, 0.006, 0.014), 0.42, 0.20, 0.58),
    "Candy": ((0.73, 0.012, 0.009), 0.33, 0.21, 0.52),
    "Oxblood": ((0.175, 0.003, 0.009), 0.39, 0.26, 0.42),
    "Carbon": ((0.014, 0.018, 0.024), 0.36, 0.37, 0.21),
    "Twill": ((0.036, 0.044, 0.058), 0.48, 0.34, 0.21),
    "Ice": ((0.83, 0.86, 0.87), 0.19, 0.23, 0.25),
    "Signal": ((1.0, 0.28, 0.008), 0.28, 0.24, 0.28),
    "Anodic": ((0.042, 0.056, 0.075), 0.79, 0.31, 0.12),
    "Gunmetal": ((0.115, 0.148, 0.196), 0.84, 0.29, 0.1),
    "Black": ((0.007, 0.009, 0.013), 0.12, 0.51, 0),
    "Nickel": ((0.61, 0.66, 0.72), 0.93, 0.21, 0.09),
    "Cut": ((0.84, 0.88, 0.92), 0.95, 0.14, 0.09),
    "Ti": ((0.48, 0.51, 0.56), 0.88, 0.26, 0.12),
    "Flutes": ((0.185, 0.21, 0.25), 0.86, 0.31, 0),
    "Copper": ((0.73, 0.285, 0.09), 0.93, 0.24, 0.18),
    "Crimson": ((0.57, 0.009, 0.015), 0.81, 0.23, 0.3),
    "Rubber": ((0.012, 0.013, 0.015), 0.0, 0.82, 0),
    "Cast": ((0.062, 0.068, 0.078), 0.72, 0.47, 0.03),
    "Braid": ((0.33, 0.36, 0.39), 0.92, 0.23, 0.27),
}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    units = bpy.context.scene.unit_settings
    units.system, units.scale_length = "METRIC", 1.0
    for name, (color, metal, rough, coat) in FINISHES.items():
        mat = bpy.data.materials.new(name)
        if not mat.node_tree:
            mat.use_nodes = True
        mat.diffuse_color = (*color, 1)
        shader = mat.node_tree.nodes.get("Principled BSDF")
        for key, value in (
            ("Base Color", (*color, 1)),
            ("Metallic", metal),
            ("Roughness", rough),
            ("Coat Weight", coat),
            ("Coat Roughness", 0.11),
        ):
            shader.inputs[key].default_value = value


def edit(obj, bevel=0, triangulate=False):
    """Orient each connected surface consistently, preserving authored sharp edges."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    if triangulate:
        # Exact CSG can split a cardinal extremum at sin(pi) and 0.
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if bevel:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=3, affect="EDGES")
    if triangulate:
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.normal_update()
    for e in bm.edges:
        e.smooth = e.calc_face_angle(pi) < 0.49
    for face in bm.faces:
        face.smooth = True
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj


def solid(name, verts, faces, finishes, bevel=0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if isinstance(finishes, str):
        finishes = [finishes] * len(faces)
    for mat in dict.fromkeys(finishes):
        mesh.materials.append(bpy.data.materials[mat])
    for face, mat in zip(mesh.polygons, finishes, strict=True):
        face.material_index = mesh.materials.find(mat)
    return edit(obj, bevel)


def paint(obj, poly, name):
    if obj.data.materials.find(name) < 0:
        obj.data.materials.append(bpy.data.materials[name])
    poly.material_index = obj.data.materials.find(name)


def csg(obj, tool, operation="DIFFERENCE", transfer=False):
    mod = obj.modifiers.new("Machine", "BOOLEAN")
    mod.operation, mod.object, mod.solver = operation, tool, "EXACT"
    if transfer:
        mod.material_mode = "TRANSFER"
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool, do_unlink=True)
    if not obj.data.polygons:
        raise ValueError(f"CSG failed on {obj.name}")
    return obj if transfer else edit(obj)


def fuse(base, *parts):
    """Remove buried faces at material interfaces before tactile export."""
    for part in parts:
        csg(base, part, "UNION", transfer=True)
    return base


def loft(name, rings, finish, closed=False):
    """Consecutive oriented sections. A cyclic profile makes a true annulus."""
    n = len(rings[0])
    verts = [v for ring in rings for v in ring]
    faces, colors = [], []

    def add(face, i, j):
        faces.append(face)
        colors.append(finish(i, j) if callable(finish) else finish)

    for i in range(len(rings) if closed else len(rings) - 1):
        a, b = i * n, (i + 1) * n % len(verts)
        for j in range(n):
            k = (j + 1) % n
            add((a + j, a + k, b + k, b + j), i, j)
    if not closed:
        add(tuple(reversed(range(n))), -1, 0)
        add(tuple(range(len(verts) - n, len(verts))), len(rings) - 1, 0)
    return solid(name, verts, faces, colors)


def box(name, center, size, finish, bevel=0.25):
    rings = [
        [
            (center[0] + a * size[0] / 2, center[1] + b * size[1] / 2, center[2] + s * size[2] / 2)
            for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ]
        for s in (-1, 1)
    ]
    return edit(loft(name, rings, finish), bevel)


def turned(name, profile, finish, center=(0, 0, 0), axis=2, n=96, closed=False):
    """(axial position, circumradius) sections, +X/+Y/+Z by cyclic permutation."""
    rings = []
    for t, r in profile:
        ring = []
        for j in range(n):
            p = (t, r * cos(TAU * j / n), r * sin(TAU * j / n))
            ring.append(tuple(center[k] + p[(k - axis) % 3] for k in range(3)))
        rings.append(ring)
    return loft(name, rings, finish, closed)


def screw(center, axis=2, radius=5, depth=3.5):
    # Real broached socket with a recessed black floor.
    r, d = radius, depth
    obj = turned(
        "SocketCap", [(0, r - 0.2), (0.2, r), (d - 0.3, r), (d, r - 0.3)], "Nickel", center, axis, 48
    )
    csg(obj, turned("Broach", [(d - 0.35, r * 0.51), (d + 1, r * 0.51)], "Black", center, axis, 6))
    for p in obj.data.polygons:
        if abs(p.center[axis] - center[axis] - d + 0.35) < 0.01:
            paint(obj, p, "Black")
    return obj


def boss(hexagon):
    """Origin on the weld face. The contact face is always 6.5 mm aft."""
    if not hexagon:
        # A 3.5 mm deep blind cup. A thin spigot on the carrier supports
        # the cup radially without enlarging the 12.8 mm tactile land.
        return turned(
            "BlindCup",
            [(3.5, 6.15), (0, 6.15), (0, 6.4), (6.15, 6.4), (6.38, 6.30), (6.5, 6.06)],
            lambda i, j: "Black" if i < 1 else "Cut" if i in (3, 4) else "Ti",
            axis=0,
        )

    # A 12 AF hex has circumradius 6.928, less than the 7 mm hole radius.
    # 16 AF gives the through-bore a 1 mm minimum wall. Keep the interior
    # circular and the flats planar, with turned chamfers on both edges.
    sections = [
        (0, 7.18, False),
        (0, 7.85, True),
        (0.15, 8, True),
        (6.2, 8, True),
        (6.5, 7.7, True),
        (6.5, 7.2, False),
        (6.3, 7, False),
        (0.18, 7, False),
    ]
    rings = []
    for x, r, hexagonal in sections:
        ring = []
        for i in range(96):
            a = TAU * i / 96
            radius = r / cos(a % (pi / 3) - pi / 6) if hexagonal else r
            ring.append((x, radius * cos(a), radius * sin(a)))
        rings.append(ring)
    return loft(
        "WeldNut",
        rings,
        lambda i, j: ("Ti", "Cut", "Nickel", "Cut", "Ti", "Cut", "Anodic", "Cut")[i],
        closed=True,
    )


def fastener():
    """One continuous closed surface from driver socket to right-hand pilot."""
    n = 144
    rings, mats = [], []

    def section(z, radius, mat):
        rings.append([(radius * cos(TAU * i / n), radius * sin(TAU * i / n), z) for i in range(n)])
        mats.append(mat)

    def flats(z, apothem, flute, mat):
        ring = []
        for i in range(n):
            a = TAU * i / n
            t = a % (pi / 3) - pi / 6
            # Five relieved flutes per flat, with untouched lands at the corners.
            cut = (0.0, 0.48, 1.0, 0.48)[i % 4] if 2 < i % 24 < 22 else 0.0
            r = (apothem - flute * cut) / cos(t)
            ring.append((r * cos(a), r * sin(a), z))
        rings.append(ring)
        mats.append(mat)

    flats(-10.4, 3.8, 0, "Flutes")
    flats(-12.62, 3.8, 0, "Cut")
    flats(-13, 4.18, 0, "Ti")
    section(-13, 6.95, "Cut")
    section(-12.88, 7.07, "Flutes")
    section(-12.88, 7.22, "Cut")
    section(-13, 7.34, "Ti")
    flats(-13, 8.35, 0, "Cut")
    flats(-12.35, 9, 0, "Ti")
    for start, end in [(-10.8, -1.15), (1.15, 14.8)]:
        flats(start, 9, 0, "Cut")
        flats(start + 0.45, 9, 0.25, "Grain")
        flats(end - 0.45, 9, 0.25, "Cut")
        flats(end, 9, 0, "Ti")
    flats(16.7, 9, 0, "Cut")
    flats(17, 8.8, 0, "Nickel")
    for z, r, m in [
        (17, 11.55, "Cut"),
        (17.45, 12, "Ti"),
        (18, 12, "Cut"),
        (18.12, 11.88, "Flutes"),
        (18.48, 11.88, "Cut"),
        (18.6, 12, "Nickel"),
        (19.75, 12, "Cut"),
        (20, 11.75, "Ti"),
        (20, 6, "Nickel"),
    ]:
        section(z, r, m)

    # Axial profile sampled on a helical phase grid. A full 3.6 mm advance
    # brings the thread back to exactly the same azimuth. Run out at the ends.
    for k in range(1, 227):
        z = 20 + k * 0.1
        amplitude = min(1.0, (z - 20) / 0.9, (42.6 - z) / 0.9)
        ring = []
        for i in range(n):
            a = TAU * i / n
            phase = ((z - 20) / 3.6 - i / n) % 1
            groove = min(1.0, max(0.0, (min(phase, 1 - phase) - 0.075) / 0.34))
            r = 6 - 0.98 * amplitude * groove
            ring.append((r * cos(a), r * sin(a), z))
        rings.append(ring)
        mats.append("Thread")
    mats[-1] = "Cut"
    section(44, 4.6, "Ti")

    def finish(i, j):
        if i < 0:
            return "Anodic"
        if mats[i] == "Grain":
            return "Flutes" if 2 <= j % 24 < 22 and j % 4 in (1, 2) else "Ti"
        if mats[i] == "Thread":
            phase = ((rings[i][0][2] + 0.05 - 20) / 3.6 - (j + 0.5) / n) % 1
            return "Cut" if min(phase, 1 - phase) < 0.075 else "Flutes" if 0.415 < phase < 0.585 else "Nickel"
        return mats[i]

    return loft("FlangedTitaniumBolt", rings, finish)


def brake():
    """Three-way hydraulic feed, in the frame of the lower banjo centre.

    Rolled ferrules terminate the woven hoses. The swept shoulders at the T
    turn into both branches with a tangent fillet. The lugs bolt to the inner
    skin, so there are no floating fittings.
    """

    def hose(name, axis, lo, hi):
        n = 48
        rings = []
        for k, t in enumerate(np.linspace(lo, hi, round((hi - lo) / 0.23) + 1)):
            ring = []
            for j in range(n):
                # Small alternating relief where the two wire families cross.
                u, v = (j + k) % 12, (j - k) % 12
                r = 4.0 - 0.075 * int(min(u, v) > 3) - 0.035 * int((u + v) % 3 == 0)
                a = TAU * j / n
                ring.append((r * cos(a), r * sin(a), t) if axis == 2 else (r * cos(a), t, -r * sin(a)))
            rings.append(ring)

        def weave(i, j):
            u, v = (j + i) % 12, (j - i) % 12
            if u > 3 and v > 3:
                return "Flutes"
            over = (j + i) // 12 % 2
            return "Cut" if (u <= 3 and over) or (v <= 3 and not over) else "Braid"

        return loft(name, rings, weave)

    lines = []
    for axis, lo, hi in [(1, -49, 0), (1, 0, 61), (2, 0, 117)]:
        pieces = [hose("Overbraid", axis, lo + 15.9, hi - 15.9)]
        for end, sign in [(lo, 1), (hi, -1)]:
            profile = [
                (4.5, 4.35),
                (6.9, 4.35),
                (7, 4.95),
                (7.3, 5.25),
                (8.1, 5.25),
                (8.3, 5.05),
                (8.8, 5.05),
                (9, 5.25),
                (13.7, 5.25),
                (13.95, 5.0),
                (14.7, 5.0),
                (14.95, 5.25),
                (15.65, 5.25),
                (16, 4.9),
            ]
            pieces.append(
                turned(
                    "Swage",
                    [(end + sign * t, r) for t, r in profile],
                    lambda i, j: "Crimson" if i in (3, 7, 11) else "Flutes" if i in (5, 9) else "Cut",
                    axis=axis,
                    n=48,
                )
            )
        lines.append(fuse(*(edit(p, triangulate=True) for p in pieces)))

    # A forged Y-junction with two radiused shoulders below the vertical run.
    rings = []
    for t in np.linspace(0, pi / 2, 13):
        z, w = 10 - 6 * cos(t), 10 - 6 * sin(t)
        rings.append([(4 * cos(a), w * sin(a), z) for a in np.arange(48) * TAU / 48])
    fillet = edit(loft("RadiusReturn", rings, "Crimson"), triangulate=True)
    terminals = []
    for y, z in [(-49, 0), (0, 0), (61, 0), (0, 117)]:
        c = (0, y, z)
        lug = turned(
            "Banjo",
            [
                (-28, 5.75),
                (-27.5, 6.25),
                (-6, 6.25),
                (-6, 6.6),
                (-5.2, 6.6),
                (-5.2, 6.9),
                (-4.9, 7),
                (4.5, 7),
                (4.9, 6.6),
                (4.9, 6.1),
                (5.65, 6.1),
                (5.65, 5.3),
                (6, 5.3),
            ],
            lambda i, j: "Copper" if i in (3, 9) else "Crimson" if 4 <= i <= 7 else "Anodic",
            c,
            0,
            64,
        )
        cap = turned(
            "UnionBolt",
            [(5.98, 5.45), (8.4, 5.45), (8.75, 5.1)],
            lambda i, j: "Nickel" if i == 0 else "Cut",
            c,
            0,
            6,
        )
        terminals.append(fuse(edit(lug, triangulate=True), edit(cap, triangulate=True)))
    tee = terminals.pop(1)
    tee.name = "HydraulicLine"
    return [fuse(tee, fillet, lines[2], lines[0], lines[1], *terminals)]


def intake(panel):
    """Blind ram-air scoop. The 1.4 mm web behind the diffuser stays intact."""

    # Smooth asymmetric foil, broad at the trailing end. All face decoration
    # lies in machined pockets behind x=0, leaving the bolt land perfectly flat.
    def uv(t):
        y = -41 + 33 * cos(t)
        z = 5 - 0.82 * (y + 41) + 24 * sin(t) * (1 - 0.38 * cos(t))
        return y, z

    def outline(x, scale):
        return [
            (x, -41 + (y + 41) * scale, 5 + (z - 5) * scale) for y, z in (uv(TAU * j / 96) for j in range(96))
        ]

    # A flame-surfaced return catches a wide highlight above the black inlet.
    sections = [
        (-1, 1.16),
        (0, 1.16),
        (0.14, 1.142),
        (0.78, 1.104),
        (1.05, 1.085),
        (1.14, 1.064),
        (1.1, 1.05),
        (0.42, 1.015),
        (0.35, 1.0),
        (0.44, 0.984),
        (1.65, 0.935),
        (3.8, 0.855),
        (4.6, 0.84),
    ]
    cutter = loft("DuctFormer", [outline(x, s) for x, s in sections], "Black")
    csg(panel, cutter)
    for p in panel.data.polygons:
        x, y, z = p.center
        if 0.001 < x < 4.61 and -80 < y < -2 and -50 < z < 66:
            paint(
                panel,
                p,
                "Candy"
                if x < 0.46
                else "Rosso"
                if x < 1.09
                else "Oxblood"
                if x < 1.7
                else "Black"
                if x > 4.57
                else "Twill",
            )

    # A diamond expanded-metal grille recessed behind three swept foils.
    # Each stamped diamond has a bright leading bevel and an ebonised centre.
    grid, faces, colors = [], [], []
    for k in range(-14, 15):
        for j in range(-13, 14):
            y = -41 + 2.85 * (j + 0.5 * (k % 2))
            z = 5 - 0.82 * (y + 41) + k * 1.55
            u = (y + 41) / 27.7
            if abs(u) > 0.90 or abs(k * 1.55) > 18.4 * sqrt(1 - u * u) * (1 - 0.38 * u) - 1.9:
                continue
            base = len(grid)
            for x, r in [(4.56, 1.0), (4.28, 0.88), (4.55, 0.69)]:
                grid.extend(
                    (x, y + dy * r, z + (dz - 0.82 * dy) * r)
                    for dy, dz in [(1.4, 0), (0, 1.52), (-1.4, 0), (0, -1.52)]
                )
            for a in (base, base + 4):
                for b in range(4):
                    c = (b + 1) % 4
                    faces.append((a + b, a + c, a + c + 4, a + b + 4))
                    colors.append("Anodic" if b in (0, 3) else "Carbon")
            faces.extend([(base + 3, base + 2, base + 1, base), tuple(range(base + 8, base + 12))])
            colors.extend(["Carbon", "Black"])
    solid("ExpandedMesh", grid, faces, colors)

    for j in (-1, 0, 1):
        rings = []
        for u in np.linspace(-0.93, 0.93, 41):
            y = -41 + 28 * u
            z = 5 - 0.82 * (y + 41) + j * 9.2 * sqrt(1 - u * u) * (1 - 0.38 * u)
            w = 1.68 - 0.9 * u * u
            rings.append(
                [
                    (x, y, z + d * w)
                    for x, d in [
                        (4.6, -1.1),
                        (1.35, -0.6),
                        (0.65, -0.22),
                        (0.54, 0.25),
                        (1.3, 0.62),
                        (4.6, 1.1),
                    ]
                ]
            )
        loft("AeroVane", rings, lambda i, k: "Gunmetal" if k == 2 else "Twill" if k == 3 else "Carbon")


def livery(panel):
    """Inlaid carbon bands, their 2x2 diagonal weave follows the chine."""
    for upper in (True, False):

        def point(t, f, x, upper=upper):
            if upper:
                y = -77 + 117 * t
                z = 77 - 10 * t - 23 * t * t
                width = 2 + 9 * sin(pi * t)
            else:
                y = -80 + 127 * t
                z = -25 - 52 * t + 3 * sin(2 * pi * t)
                width = 3 + 13 * sin(pi * t)
            return (x, y, z - width * f)

        # Trim painted directly onto a recessed ribbon, with a fine metallic edge.
        rings = [
            [point(t, 0, -1), point(t, 0, 0.72), point(t, 1, 0.72), point(t, 1, -1)]
            for t in np.linspace(0, 1, 81)
        ]
        csg(panel, loft("StripeDie", rings, "Black"))
        rings = []
        for t in np.linspace(0, 1, 161):
            f = [0, 0.17, 0.21, 0.28, 0.32] + list(np.linspace(0.37, 1, 11))
            rings.append([point(t, u, 0.16) for u in f] + [point(t, 1, 0.71), point(t, 0, 0.71)])

        def weave(i, j):
            if i < 0 or j >= 15:
                return "Carbon"
            if j < 5:
                return ["Ice", "Carbon", "Signal", "Carbon", "Gunmetal"][j]
            return ("Twill", "Twill", "Carbon", "Carbon")[(i // 2 - j) % 4]

        loft("CarbonInlay", rings, weave)


def casting():
    """Asymmetric cast radii in YZ with a rolled, painted leading edge."""

    def section(x, inset):
        ring = []
        for i, (y, z, r) in enumerate([(45, 75, 10), (-67, 67, 18), (-66, -76, 19), (40, -80, 15)]):
            for a in np.linspace(i * pi / 2, (i + 1) * pi / 2, 13):
                ring.append((x, y + (r - inset) * cos(a), z + (r - inset) * sin(a)))
        return ring

    edge = [(0, 3.4), (0.14, 2.5), (0.51, 1.62), (1.1, 0.9), (1.9, 0.37), (2.8, 0.09), (3.4, 0)]
    return loft("Cowl", [section(x, r) for x, r in edge + [(88 - x, r) for x, r in edge[::-1]]], "Rosso")


def seam_detail(body):
    # The panel breaks just outboard of the three identical load-bearing seats.
    stations = [
        (46, -78),
        (44, -74),
        (39, -66),
        (37.5, -60),
        (37.5, 44),
        (38, 48),
        (40, 53),
        (45, 62),
        (46, 66),
        (46, 76),
    ]
    rings = [
        [(-0.5, y - 0.55, z), (0.8, y - 0.35, z), (0.8, y + 0.35, z), (-0.5, y + 0.55, z)]
        for y, z in stations
    ]
    csg(body, loft("FlangeSeam", rings, "Black"))
    for p in body.data.polygons:
        x, y, z = p.center
        if 0.001 < x < 0.81 and 36.9 < y < 47 and -78.01 < z < 76.01:
            paint(body, p, "Oxblood" if y < 37.5 else "Carbon")
    for z in (-59, 55):
        y = 29
        csg(
            body,
            turned(
                "FlushSocket", [(-1, 4.45), (0, 4.45), (0.4, 4.05), (2, 4.05)], "Anodic", (0, y, z), 0, 48
            ),
        )
        cap = screw((0, y, z), axis=0, radius=3.65, depth=1.75)
        cap.name = "CowlFastener"
        cap.data.transform(
            Matrix.Translation((2, y, z)) @ Matrix.Rotation(pi, 4, "Y") @ Matrix.Translation((0, -y, -z))
        )

    # Milled slashes on the forward return face. The port remains 44 mm clear.
    for side in (-1, 1):
        y = -15 + 70 * side
        for j in range(5):
            z = -43 + 19 * j
            rings = [
                [
                    (x, y + side * d, z - 0.51 * (x - 19) + h)
                    for d, h in [(1, -w), (-0.65, -w), (-0.65, w), (1, w)]
                ]
                for x, w in [(13, 0.45), (15, 2), (30, 3.9), (33, 3.6), (34, 2.45)]
            ]
            csg(body, loft("ReturnVent", rings, "Black"))
    for p in body.data.polygons:
        x, y, z = p.center
        if 12.9 < x < 34.1 and 69.3 < abs(y + 15) < 69.999 and -57 < z < 43:
            paint(body, p, "Black" if abs(y + 15) < 69.4 else "Gunmetal")


def fairing():
    # Machine one closed casting. The cutter for the port overlaps the cavity
    # but does not shave the 4 mm rear wall or the 34 mm forward return.
    body = casting()
    csg(body, box("Port", (62, 54, 1), (44, 6, 146), "Cast", 0))
    # Pierce first so normal repair never sees a disconnected negative shell.
    csg(body, box("Core", (45, -13, -5), (78, 130, 166), "Cast", 0))
    for p in body.data.polygons:
        x, y, z = p.center
        if x >= 5.99:
            paint(body, p, "Cast" if x > 8 else "Anodic")
    seam_detail(body)
    intake(body)
    livery(body)
    for z in (32, 0, -32):
        center = (0, 20, z)
        csg(
            body,
            turned(
                "Carrier",
                [(5, 11.7), (6.45, 11.7), (7, 11.15), (9.9, 11.15), (10.35, 10.7), (11.5, 10.7)],
                "Cast",
                center,
                0,
                96,
            ),
            "UNION",
        )
        # Concentric counterbore, black anodized seat and 14 mm lead-in.
        profile = [
            (-1, 11.4),
            (0, 11.4),
            (0.16, 11.24),
            (0.16, 11),
            (0.06, 10.9),
            (0.06, 9.3),
            (1.36, 8),
            (10, 8),
            (10, 7),
            (13, 7),
        ]
        csg(body, turned("Reamer", profile, "Black", center, 0, 96))
        for p in body.data.polygons:
            x, y, h = p.center
            r = np.hypot(y - 20, h - z)
            if 0.001 < x <= 11.51 and r < 11.8:
                if x >= 6 and r > 8.1:
                    paint(body, p, "Cast" if x < 10 else "Anodic")
                else:
                    paint(
                        body,
                        p,
                        "Black"
                        if x > 1.35
                        else "Gunmetal"
                        if r > 11.23 or 10.89 < r < 11
                        else "Anodic"
                        if r > 9.29
                        else "Carbon",
                    )
        # Solid geometry for optics only. Both hands and the shank can cross
        # these zero-contact rubber diaphragms, independent of slot selection.
        turned("Iris", [(9.78, 8.1), (9.96, 8.1)], "Black", center, 0, 96)

    box("DustFlap", (62, 54.65, 1), (44.6, 0.7, 146.6), "Rubber", 0)
    for x in range(42, 84, 7):
        box("RubberPleat", (x, 54.96, 1), (0.55, 0.08, 145.8), "Black", 0.025)

    # Separate raised seals, die-cast ribs and captive fasteners avoid shading
    # discontinuities along the broad painted flats.
    for side in (-1, 1):
        y = -15 + 70 * side
        csg(body, box("Seam", (7, y, -5), (2.15, 0.8, 139), "Black", 0.22))
        for z in (-70, 61):
            csg(body, turned("CapSeat", [(-1.25, 4.35), (1.25, 4.35)], "Black", (19, y, z), 1, 48))
            cap = screw((19, y - 1.25, z), axis=1, radius=3.65, depth=1.15)
            cap.name = "CowlFastener"
            if side < 0:
                cap.data.transform(
                    Matrix.Translation((0, y, z))
                    @ Matrix.Rotation(pi, 4, "X")
                    @ Matrix.Translation((0, -y, -z))
                )
    for z in (-95, 85):
        csg(body, box("Seam", (7, -15, z), (2.15, 99, 0.8), "Black", 0.22))
    # Recessed longitudinal cooling flutes on the roof and rear bulkhead.
    for k in range(7):
        y = -65 + 16 * k
        csg(body, box("AirChannel", (46, y, 85), (58, 8, 2.8), "Cast", 1.25))
    for k in range(8):
        z = -68 + 18 * k
        csg(body, box("CastingWeb", (88, -15, z), (2.4, 108, 9), "Cast", 1))
    for p in body.data.polygons:
        x, y, z = p.center
        if (x > 12 and 83 < z < 84.999) or 86.5 < x < 87.999:
            paint(body, p, "Anodic" if abs(p.normal.y) > 0.15 else "Cast")
    return [body]


def stand():
    box("Bench_Plate", (50, -12.5, -154), (124, 199, 12), "Anodic", 1.4)
    for y in (-100, 75):
        for x in (0, 100):
            screw((x, y, -148))
    for y in (-61, 31):
        box("Riser", (44, y, -121.5), (64, 20, 53), "Gunmetal", 1.5)
        for x in (12, 76):
            box("Riser", (x, y, -121.5), (0.25, 11, 49), "Carbon", 0.11)
        for x in (1, 87):
            screw((x, y, -148), radius=4, depth=3)
    box("Bench_Index", (-12, -12.5, -154), (0.04, 73, 1.1), "Candy", 0.015)


def tray():
    parts = [box("MagneticBase", (0, 0, 3), (106, 140, 6), "Gunmetal", 0.65)]
    for s in (-1, 1):
        parts.append(box("Rail", (0, 68 * s, 9), (106, 4, 6), "Anodic", 0.45))
        parts.append(box("Rail", (51 * s, 0, 9), (4, 131.8, 6), "Anodic", 0.45))
    parts.append(
        turned(
            "Keeper",
            [
                (6, 8),
                (6, 17.5),
                (6.5, 18),
                (9, 18),
                (9.35, 17.65),
                (26, 17.65),
                (26.35, 18),
                (28.6, 18),
                (28.9, 17.7),
                (30.2, 17.7),
                (30.5, 18),
                (32.5, 18),
                (33, 17.5),
                (33, 8.5),
                (32.5, 8),
            ],
            lambda i, j: (
                "Crimson"
                if i == 8
                else "Cut"
                if i in (1, 3, 5, 7, 9, 11, 13)
                else "Carbon"
                if i == 14
                else "Anodic"
            ),
            closed=True,
        )
    )
    for r, mat in [(25, "Signal"), (26.5, "Nickel")]:
        turned("Datum", [(6, r), (6, r + 0.45), (6.07, r + 0.45), (6.07, r)], mat, closed=True)
    for s in (-1, 1):
        for j in range(-3, 4):
            box(
                "Index",
                (j * 5, s * 55, 6.08),
                (1.1, 9 if j == 0 else 5, 0.16),
                "Signal" if j == 0 else "Twill",
                0.05,
            )
    return [fuse(*parts)]


def validate(obj):
    """Check each oriented component using bmesh after final triangulation."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bad = sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
    assert not bad and all(v.is_manifold for v in bm.verts), (obj.name, bad)
    assert all(f.calc_area() > 1e-10 for f in bm.faces), obj.name
    volume = bm.calc_volume(signed=True)
    assert volume > 0, (obj.name, volume)
    bm.free()
    return volume


def write_mesh(name, objects):
    path = OBJ / f"f1_{name}.obj"
    volume = 0
    count = 0
    with path.open("w", encoding="ascii") as stream:
        stream.write("# RoboExact F1 | metres | Z up\n")
        for obj in objects:
            volume += validate(obj)
            mesh = obj.data
            for v in mesh.vertices:
                stream.write("v {:.10f} {:.10f} {:.10f}\n".format(*(v.co * 0.001)))
            for p in mesh.polygons:
                stream.write("f {} {} {}\n".format(*(i + count + 1 for i in p.vertices)))
            count += len(mesh.vertices)
    print(f"F1 {name}: {count} vertices, non_manifold_edges=0, outward, {volume:.3f} mm^3")


def check_usd(path, expected):
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    assert str(root.GetPath()) == "/Asset"
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
    bounds = cache.ComputeWorldBound(root).ComputeAlignedRange()
    actual = np.array([bounds.GetMin(), bounds.GetMax()]) * 1000
    np.testing.assert_allclose(actual, expected, atol=0.002)
    materials = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
    assert len(materials) >= 2
    layer = stage.GetRootLayer()
    assert not layer.GetExternalReferences()
    data = layer.ExportToString()
    assert not any(t in data for t in ("@/", "@file:", "/Users/", "/home/", "/private/", "C:\\"))
    assert "UsdPreviewSurface" in data
    print(f"{path.name}: {len(materials)} PBR finishes, mm {actual.round(3).tolist()}")


def receiver_variants(path):
    """Bake the standalone tactile meshes into the variants, with no file arcs."""
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    layer = stage.GetRootLayer()
    variants = root.GetVariantSets().AddVariantSet("true_slot")

    def install(template, name, x, z):
        target = root.GetPath().AppendChild(name)
        spec = stage.GetEditTarget().MapToSpecPath(target)
        assert Sdf.CopySpec(layer, root.GetPath().AppendChild(template), layer, spec)
        receiver = UsdGeom.Xformable(stage.GetPrimAtPath(target))
        receiver.MakeMatrixXform().Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(x, 0.020, z)))

    for index in range(3):
        variants.AddVariant(str(index))
        variants.SetVariantSelection(str(index))
        with variants.GetVariantEditContext():
            for i, z in enumerate((0.032, 0.0, -0.032)):
                install("WeldNut" if i == index else "BlindCup", f"Receiver_{i}", 0.0115, z)
                if i != index:
                    install("Adapter", f"Sleeve_{i}", 0.010, z)
    for template in ("WeldNut", "BlindCup", "Adapter"):
        stage.RemovePrim(root.GetPath().AppendChild(template))
    variants.SetVariantSelection("0")
    layer.Save()


def check_partition():
    """Union copies of the light seals and shell for a view-independent check.

    A through path, however narrow, would connect the two boundary surfaces.
    Discard this diagnostic solid. Only the unsealed shell goes into the OBJ.
    """

    def duplicate(obj):
        clone = obj.copy()
        clone.data = obj.data.copy()
        bpy.context.collection.objects.link(clone)
        return clone

    seals = [obj for obj in bpy.context.scene.objects if obj.name.startswith(("DustFlap", "Iris"))]
    assert len(seals) == 4
    skin = duplicate(bpy.data.objects["Cowl"])
    for obj in seals:
        csg(skin, duplicate(obj), "UNION")
    edit(skin, triangulate=True)
    validate(skin)
    bm = bmesh.new()
    bm.from_mesh(skin.data)
    remaining = set(bm.verts)
    bounds = []
    while remaining:
        stack = [remaining.pop()]
        points = []
        while stack:
            vertex = stack.pop()
            points.append(vertex.co[:])
            for edge in vertex.link_edges:
                neighbor = edge.other_vert(vertex)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        bounds.append([np.min(points, axis=0), np.max(points, axis=0)])
    bm.free()
    bpy.data.objects.remove(skin, do_unlink=True)
    bounds.sort(key=lambda pair: pair[0][0])
    np.testing.assert_allclose(
        bounds, [[[0, -85, -95], [88, 55, 85]], [[6, -78, -88], [84, 54.3, 78]]], atol=0.001
    )
    print("Optical shell: separate exterior and interior surfaces")


def optical_check():
    """Exercise the actual triangles of the fixed skin and optical seals.

    The wall with the four seals is a closed separating surface. Test the
    extremal oblique rays and dense axial samples as a regression check.
    """
    objects = [o for o in bpy.context.scene.objects if o.name.startswith(("Cowl", "Iris", "DustFlap"))]
    vs, fs = [], []
    for o in objects:
        n = len(vs)
        vs.extend(v.co.copy() for v in o.data.vertices)
        fs.extend(tuple(n + k for k in f.vertices) for f in o.data.polygons)
    tree = BVHTree.FromPolygons(vs, fs, all_triangles=True)

    # With the optical elements removed there must be real free space.
    mesh = bpy.data.objects["Cowl"].data
    rigid = BVHTree.FromPolygons(
        [v.co[:] for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons], all_triangles=True
    )
    for z in (-32, 0, 32):
        for eye, axis, d in [
            ((-5, 20, z), (1, 0, 0), 89),
            ((62, 90, z), (0, -1, 0), 168),
            ((20, 0, z), (-1, 0, 0), 14),
        ]:
            np.testing.assert_allclose(rigid.ray_cast(eye, axis)[3], d, atol=0.001)

    def blocked(start, end):
        v = Vector(end) - Vector(start)
        return tree.ray_cast(Vector(start), v.normalized(), v.length)[0] is not None

    count = 0
    for z in (-32, 0, 32):
        for x in (11.5, 15.0, 18.0):
            for a in np.arange(32) * TAU / 32:
                target = (x, 20 + 9.25 * cos(a), z + 9.25 * sin(a))
                for eye in [
                    (-300, 0, 420),
                    (-100, 230, 75),
                    (-150, -150, 0),
                    (62, 180, z),
                    (250, 0, z),
                    (x, -200, z),
                ]:
                    assert blocked(eye, target), (eye, target)
                    count += 1
        for y in range(12, 29):
            for h in range(z - 8, z + 9):
                assert blocked((-1, y, h), (11.5, y, h))
                count += 1
    for x in range(40, 85):
        for z in range(-72, 75):
            assert blocked((x, 65, z), (x, 50, z))
            count += 1
    print(f"Fixed optical enclosure: 0/{count} rays reached interior targets")


def export(name, parts=(), obj_name=None):
    objects = list(bpy.context.scene.objects)
    for obj in objects:
        edit(obj, triangulate=True)
    if name == "fairing_assembly":
        optical_check()
    if parts:
        write_mesh(obj_name or name, parts)
    points = np.array([tuple(v.co) for ob in objects for v in ob.data.vertices])
    expected = [points.min(0), points.max(0)]
    for obj in objects:
        obj.data.transform(Matrix.Scale(0.001, 4))
        obj.data.update()
    path = USD / f"f1_{name}.usd"
    status = bpy.ops.wm.usd_export(
        filepath=str(path),
        selected_objects_only=False,
        export_animation=False,
        export_normals=True,
        export_uvmaps=True,
        export_materials=True,
        generate_preview_surface=True,
        generate_materialx_network=False,
        export_textures_mode="KEEP",
        relative_paths=True,
        convert_orientation=False,
        root_prim_path="/Asset",
        meters_per_unit=1.0,
        export_lights=False,
        export_cameras=False,
    )
    assert status == {"FINISHED"}
    if name == "fairing_assembly":
        receiver_variants(path)
    check_usd(path, expected)


def main():
    for folder in (USD, OBJ):
        folder.mkdir(parents=True, exist_ok=True)
    for name, make in (
        ("hex_boss", lambda: boss(True)),
        ("dummy_boss", lambda: boss(False)),
        ("fastener_stud", fastener),
    ):
        reset()
        export(name, [make()])
    reset()
    export("brake_line", brake())
    reset()
    export("parts_tray", tray())
    reset()
    parts = fairing()
    check_partition()
    stand()
    boss(True)
    boss(False)
    turned("Adapter", [(0, 6.15), (0, 7), (1.5, 7), (1.5, 6.15)], "Anodic", axis=0, closed=True)
    export("fairing_assembly", parts, "fairing_wall")
    print("F1 export verified")


if __name__ == "__main__":
    main()
