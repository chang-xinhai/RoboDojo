"""Build and check the five G1 assets with Blender in background mode.

Machining dimensions below are mm. Exports are Z-up metres in the housing
floor frame, except for the dock (bench datum). The flat cradle and moving
drum share the X axle at the origin. Inclination lives only in the joint.
The planet's grip frame seats at (0, -40.5, 0) without any rotation.
"""

from functools import cache
from math import atan, cos, pi, radians, sin, sqrt, tan
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt

ROOT = Path(__file__).resolve().parents[1] / "assets"
ORBIT, BORE, CHAMFER = 40.5, 5.2, 0.6
TARGET = (0, -ORBIT, 0)
IDLERS = ((-ORBIT, 0, 0), (ORBIT, 0, 0))
LUG_SIZE, LUG_CENTER = (56, 22, 14), (0, -44, -29)
BOLTS = 8
# Linear base colour, metallic, roughness. All finishes are embedded in USD.
FINISH = {
    "Gunmetal": ((0.056, 0.073, 0.094), 0.79, 0.32),
    "Graphite": ((0.018, 0.024, 0.034), 0.65, 0.39),
    "Slate": ((0.14, 0.176, 0.215), 0.78, 0.29),
    "GroundSteel": ((0.53, 0.59, 0.65), 0.94, 0.26),
    "Hardened": ((0.29, 0.35, 0.42), 0.96, 0.23),
    "Lapped": ((0.78, 0.82, 0.86), 0.96, 0.16),
    "Bronze": ((0.73, 0.355, 0.105), 0.88, 0.24),
    "Sapphire": ((0.012, 0.19, 0.81), 0.62, 0.24),
    "SunGold": ((0.98, 0.49, 0.076), 0.79, 0.26),
    "GunmetalSteel": ((0.042, 0.062, 0.09), 0.78, 0.31),
    "CarrierBed": ((0.235, 0.295, 0.35), 0.68, 0.38),
    "Titanium": ((0.79, 0.86, 0.94), 0.79, 0.26),
    "MachinedSilver": ((0.68, 0.75, 0.83), 0.85, 0.29),
    "Indigo": ((0.009, 0.052, 0.17), 0.78, 0.27),
    "Aluminium": ((0.64, 0.701, 0.76), 0.84, 0.3),
    "Recess": ((0.095, 0.15, 0.215), 0.86, 0.34),
    "Index": ((0.98, 0.58, 0.093), 0.42, 0.25),
}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0
    for name, (color, metal, rough) in FINISH.items():
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1)
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1)
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Roughness"].default_value = rough
        if name in ("Sapphire", "Indigo"):
            shader.inputs["Coat Weight"].default_value = 0.32


def polar(r, a):
    return np.array([r * np.cos(a), r * np.sin(a)]).T


def spin(p, a):
    return np.array(p) @ np.array([[cos(a), sin(a)], [-sin(a), cos(a)]])


def gear_profile(n):
    """Repeat one pitch from the leading root to the next, counterclockwise."""
    side = -1 if n == 28 else 1
    module, backlash = 4.5, 0.90
    r = module * n / 2
    base = r * cos(radians(20))
    root, tip = r - side * 1.25 * module, r + side * module
    half_pitch = pi / (2 * n) - backlash / (4 * r)

    def angle(radius):
        t = sqrt(max(0, (radius / base) ** 2 - 1))
        # Ease the last 15 microns at the 10T base to clear the next
        # internal tooth as it rolls out below the involute.
        relief = 0.015 / base if n == 10 and radius == base else 0
        return half_pitch + side * (tan(radians(20)) - radians(20) - (t - atan(t))) - relief

    # Stop the involute at the base circle. Relieve the 10T dedendum for
    # clearance against the 28T addendum below the line of action.
    root_angle = angle(root) - (0.30 * (base - root) / root if n == 10 else 0)
    end = tip if side == 1 else root
    radii = [*np.linspace(base, r, 7), *np.linspace(r, end, 10)[1:]]
    # Sample the line-of-action contact exactly at both backlash limits.
    roll = (pi * module + backlash) * cos(radians(20)) / 4
    contact = sqrt(base**2 + (r * sin(radians(20)) + (-roll if n == 8 else roll)) ** 2)
    radii[np.argmin(np.abs(np.array(radii) - contact))] = contact
    flank = [polar(d, angle(d)) for d in radii]
    if side == 1:
        flank.insert(0, polar(root, root_angle))
    else:
        flank = flank[::-1] + [polar(tip, angle(tip))]
    land = polar(tip, np.linspace(-angle(tip), angle(tip), 5)[1:-1])
    fillet = polar(root, np.linspace(root_angle, 2 * pi / n - root_angle, 9)[1:-1])
    tooth = np.vstack([np.array(flank) * [1, -1], land, flank[::-1], fillet])
    return np.vstack([spin(tooth, (i + (0 if n == 10 else 0.5)) * 2 * pi / n) for i in range(n)])


def offset(poly, d):
    """Offset each flank along its normal by d, intersecting adjacent offset lines."""
    edge = np.roll(poly, -1, axis=0) - poly
    normal = np.column_stack((-edge[:, 1], edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
    other = np.roll(normal, 1, axis=0)
    return poly + d * (normal + other) / (1 + (normal * other).sum(axis=1))[:, None]


def circle(radius, count=96, phase=0):
    return polar(radius, phase + np.arange(count) * 2 * pi / count)


def check(bm, name):
    bad = sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
    volume = bm.calc_volume(signed=True)
    if bad or volume <= 0 or any(not v.is_manifold for v in bm.verts):
        raise ValueError(f"{name} bad edges={bad} signed volume={volume}")
    return volume


class Part:
    """Loft closed sections, stitching the planar shoulders with constrained triangles."""

    def __init__(self, name):
        self.name = name
        self.verts, self.faces, self.colors = [], [], []

    def loop(self, xy, z):
        start = len(self.verts)
        self.verts.extend((x, y, z) for x, y in xy)
        return list(range(start, len(self.verts)))

    def face(self, idx, mat):
        self.faces.append(idx)
        self.colors.append(mat)

    def join(self, a, b, mat):
        if len(a) != len(b):
            raise ValueError(self.name)
        for i in range(len(a)):
            self.face((a[i - 1], a[i], b[i], b[i - 1]), mat)

    def cap(self, outer, mat, *holes):
        # CDT preserves even collinear boundary samples on the grip flats.
        ids, loops = [], []
        for contour in (outer, *holes):
            loops.append(list(range(len(ids), len(ids) + len(contour))))
            ids.extend(contour)
        pts = [Vector(self.verts[i][:2]) for i in ids]
        _, _, triangles, src, _, regions = delaunay_2d_cdt(pts, [], loops, 1, 1e-6)
        for tri, region in zip(triangles, regions):
            if region == [0]:
                self.face([ids[src[i][0]] for i in tri], mat)

    def loft(self, layers, *, closed=False):
        """Each material coats the surface leading TO its section."""
        first = last = None
        for section, z, material in layers:
            ring = self.loop(section, z)
            if last is None:
                first = ring
            else:
                self.join(last, ring, material)
            last = ring
        if closed:
            self.join(last, first, layers[0][2])
        return first, last

    def finish(self, center=(0, 0, 0), rot=None):
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata(self.verts, [], self.faces)
        slots = list(dict.fromkeys(self.colors))
        for m in slots:
            mesh.materials.append(bpy.data.materials[m])
        for face, color in zip(mesh.polygons, self.colors):
            face.material_index = slots.index(color)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        if bm.calc_volume(signed=True) < 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        check(bm, self.name)
        for face in bm.faces:
            face.smooth = True
        for edge in bm.edges:
            edge.smooth = edge.calc_face_angle() < radians(28)
        bm.to_mesh(mesh)
        bm.free()
        # Geometry is baked into its mechanical parent, with no hidden unit scale.
        pose = Matrix.Translation(center) @ (Matrix.Identity(4) if rot is None else rot)
        mesh.transform(Matrix.Scale(0.001, 4) @ pose)
        mesh.update()
        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def turned(name, path, center=(0, 0, 0), *, hollow=False, count=96, **pose):
    part = Part(name)
    low, high = part.loft([(circle(r, count), z, mat) for r, z, mat in path], closed=hollow)
    if not hollow:
        part.cap(low, path[0][2])
        part.cap(high, path[-1][2])
    return part.finish(center, **pose)


def block(name, size, center, mat, bevel=1, **pose):
    x, y, z = np.array(size) / 2
    outline = np.array([[-x, -y], [x, -y], [x, y], [-x, y]])
    part = Part(name)
    for pt in outline:
        part.verts.append((*pt, -z))
    for pt in outline:
        part.verts.append((*pt, z))
    part.join(range(4), range(4, 8), mat)
    part.face([3, 2, 1, 0], mat)
    part.face([4, 5, 6, 7], mat)
    return bevel_part(part, center, bevel, **pose)


def bevel_part(part, center, bevel, **pose):
    mesh = bpy.data.meshes.new("Blank")
    mesh.from_pydata(part.verts, [], part.faces)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=3, affect="EDGES")
    bm.verts.index_update()
    part.verts = [tuple(v.co) for v in bm.verts]
    part.faces = [[v.index for v in f.verts] for f in bm.faces]
    part.colors = [part.colors[0]] * len(part.faces)
    bm.free()
    bpy.data.meshes.remove(mesh)
    return part.finish(center, **pose)


def socket(name, xyz, scale=1, **pose):
    """M6 head with a real 5 mm across-flats hex recess. Origin at head top."""
    part = Part(name)

    def loop(r, z, n=48):
        return circle(scale * r, n), z * scale

    bottom, lip = part.loft(
        [
            (*loop(4.7, -6), "Hardened"),
            (*loop(5, -5.7), "Hardened"),
            (*loop(5, -0.45), "Slate"),
            (*loop(4.55, 0), "Lapped"),
        ]
    )
    mouth, well = part.loft(
        [
            (*loop(3.18, 0, 6), "GroundSteel"),
            (*loop(5 / sqrt(3), -0.25, 6), "Lapped"),
            (*loop(5 / sqrt(3), -3.2, 6), "Graphite"),
        ]
    )
    part.cap(bottom, "Hardened")
    part.cap(lip, "GroundSteel", mouth)
    part.cap(well, "Recess")
    part.finish(xyz, **pose)


def grip_outline(z, trim=0):
    # Flats occupy the 14.3 x 18.6 mm optical window on both opposing pads.
    xs = np.unique(np.r_[np.arange(-9, 9.1, 0.5), 2.4, 2.8, 5.2, 5.6])
    taper = np.clip((9 - abs(xs)) / 1.5, 0, 1)
    depth = max(0, 1 - abs(abs(z - 48) - 5) / 1.2, 1 - abs(z - 48) / 1.2)
    flute = 0.72 * taper * depth
    keyway = 1.05 * np.clip((1.6 - abs(xs - 4)) / 0.5, 0, 1) * np.clip((3.6 - abs(z - 50.5)) / 0.6, 0, 1)
    ys = 17 - trim - np.maximum(flute, keyway)
    # A constant 3 mm corner radius rolls into the 24 mm side flats.
    corner = np.array([9, 14]) + polar(3 - trim, np.linspace(0, pi / 2, 7)[:-1])
    return np.vstack(
        [
            np.column_stack([xs, -ys]),
            corner[::-1] * [1, -1],
            corner,
            np.column_stack([xs[::-1], ys[::-1]]),
            corner[::-1] * [-1, 1],
            -corner,
        ]
    )


def grip(part):
    zs = sorted(
        {21.5, 24, 25, 46.9, 47.5, 53.5, 54.1, 63, 64, 67}
        | {c + d for c in (43, 48, 53) for d in (-1.2, -0.45, 0, 0.45, 1.2)}
    )
    last = None
    for z in zs:
        outline = grip_outline(z)
        ring = part.loop(outline, z)
        if last is None:
            bottom = ring
        else:
            part.join(last, ring, "Titanium" if z in (24, 64) else "Sapphire")
            for i in range(len(ring)):
                quad = np.array([part.verts[j] for j in part.faces[i - len(ring)]])
                if abs(quad[:, 0].mean()) < 8.9 and abs(quad[:, 1]).mean() < 16.99:
                    part.colors[i - len(ring)] = "Indigo"
        last = ring
    lip = part.loop(grip_outline(68, 1), 68)
    part.join(last, lip, "Lapped")
    return bottom, lip


def gear(n, name, center=(0, 0, 0), *, stem=False):
    part = Part(name)
    shape = gear_profile(n)
    # A quarter turn is 2.5 pitches of the 10T wheel. Index the teeth,
    # leaving the jaw flats and asymmetric tactile keyway in their frame.
    if stem:
        shape = spin(shape, pi / n)
    finish = {8: "SunGold", 10: "Titanium" if stem else "GunmetalSteel", 28: "MachinedSilver"}[n]
    flank = {8: "Bronze", 10: "GroundSteel" if stem else "Gunmetal", 28: "GroundSteel"}[n]
    internal = n == 28
    lower, upper = part.loft(
        [
            (shape, 2, finish),
            (shape, 16 - CHAMFER, flank),
            (offset(shape, -CHAMFER if internal else CHAMFER), 16, finish if n == 8 else "Lapped"),
        ]
    )
    if internal:
        low, high = part.loft([(circle(69.75, 224), 2, "Hardened"), (circle(69.75, 224), 16, "Hardened")])
        part.cap(low, "Hardened", lower)
        part.cap(high, finish, upper)
    else:
        # Continuous shell from the gear to the grip, including a through bore.
        radius = BORE if n == 10 else 4.0
        top = 68 if stem else 16
        entrance, exit_lip = part.loft(
            [
                (circle(radius + 0.55), 2, "Lapped"),
                (circle(radius), 2.55, "Lapped"),
                (circle(radius), top - 0.5, "Hardened"),
                (circle(radius + 0.5), top, "Lapped"),
            ]
        )
        part.cap(lower, finish, entrance)
        if stem:
            foot, shoulder = part.loft(
                [
                    (circle(14.6), 16, "Sapphire"),
                    (circle(14.6), 17, "Indigo"),
                    (circle(14.3), 17.3, "Lapped"),
                    (circle(14.3), 19.7, "Sapphire"),
                    (circle(11.4), 21.5, "Sapphire"),
                ]
            )
            part.cap(upper, finish, foot)
            heel, crown = grip(part)
            part.cap(heel, "Indigo", shoulder)
            trim, eye = part.loft(
                [
                    (circle(10.6), 68, "Sapphire"),
                    (circle(10.2), 67.6, "Hardened"),
                    (circle(9.7), 67.6, "Indigo"),
                    (circle(9.3), 68, "Lapped"),
                    (circle(7.2), 68, "Sapphire"),
                    (circle(6.8), 67.85, "Bronze"),
                    (circle(6.45), 68, "Bronze"),
                ]
            )
            part.cap(crown, "Sapphire", trim)
            part.cap(eye, "GroundSteel", exit_lip)
        else:
            outer, inner = part.loft(
                [
                    (circle(10.7), 16, "Hardened"),
                    (circle(10.3), 15.65, "Lapped"),
                    (circle(9.6), 15.65, "Slate"),
                    (circle(9.3), 16, "Hardened"),
                    (circle(8.1), 16, "Bronze"),
                    (circle(7.8), 15.8, "Hardened"),
                    (circle(7.4), 16, "Lapped"),
                ]
            )
            part.cap(upper, finish, outer)
            part.cap(inner, finish, exit_lip)
    part.finish(center)


def retaining_flange():
    # Flush M6 heads on a 142 mm bolt circle. Only the exposed 1.95 mm of
    # each head is modelled above the ring insert. None protrudes above z=18.
    plate = Part("RetainingFlange")
    outer, top_outer = plate.loft(
        [
            (circle(76, 224), 16, "Gunmetal"),
            (circle(76, 224), 17.85, "Gunmetal"),
            (circle(75.85, 224), 18, "GroundSteel"),
        ]
    )
    # Scallop the lip between fasteners. The 27 mm tip radius needs
    # 40.5 + 27 = 67.5 mm during the entire approach, even above the teeth.
    theta = np.arange(720) * pi / 360
    # Place every socket between cardinal carrier axes, including -Y.
    distance = abs(np.arange(720) % (720 // BOLTS) - 360 / BOLTS) / 2
    fillet = np.clip((distance - 4) / 4, 0, 1)
    lip = 66 + 3 * fillet**2 * (3 - 2 * fillet)
    top_inner, inner = plate.loft(
        [
            (polar(lip + 0.15, theta), 18, "Gunmetal"),
            (polar(lip, theta), 17.85, "Lapped"),
            (polar(lip, theta), 16, "Hardened"),
        ]
    )
    holes, sockets = [], []
    for i in range(BOLTS):
        xy = polar(71, (i + 0.5) * 2 * pi / BOLTS)
        bottom, top = plate.loft(
            [(circle(4.8, 64) + xy, 16, "Graphite"), (circle(4.8, 64) + xy, 18, "Graphite")]
        )
        holes.append(bottom)
        sockets.append(top)
        bolt = Part(f"M6_{i + 1:02d}")
        foot, rim = bolt.loft(
            [
                (circle(4.7, 48), 16, "Slate"),
                (circle(4.7, 48), 17.65, "Hardened"),
                (circle(4.38, 48), 17.95, "Lapped"),
            ]
        )
        hexagon, well = bolt.loft(
            [
                (circle(3.14, 6), 17.95, "Hardened"),
                (circle(5 / sqrt(3), 6), 17.68, "Lapped"),
                (circle(5 / sqrt(3), 6), 16.1, "Graphite"),
            ]
        )
        bolt.cap(foot, "Hardened")
        bolt.cap(rim, "GroundSteel", hexagon)
        bolt.cap(well, "Graphite")
        bolt.finish((*xy, 0))
    plate.cap(outer, "Gunmetal", inner, *holes)
    plate.cap(top_outer, "Gunmetal", top_inner, *sockets)
    plate.finish()


def carrier_pin(center, name, radius, height):
    turned(
        name + "Bush",
        [
            (radius + 0.1, 0, "Recess"),
            (11.7, 0, "Bronze"),
            (11.7, 1.65, "Bronze"),
            (11.35, 2, "Lapped"),
            (9.5, 2, "Bronze"),
            (9.25, 1.85, "Recess"),
            (8.85, 1.85, "Hardened"),
            (8.6, 2, "Bronze"),
            (radius + 0.1, 2, "Bronze"),
        ],
        center,
        hollow=True,
    )
    turned(
        name + "Pin",
        [
            (radius, 0, "Hardened"),
            (radius, height - 0.5, "GroundSteel"),
            (radius - 0.5, height, "Lapped"),
            (radius - 1, height, "Hardened"),
            (radius - 1.2, height - 0.1, "GroundSteel"),
            (1.1, height - 0.1, "GroundSteel"),
            (0.7, height - 0.5, "Slate"),
        ],
        center,
    )


def brace():
    # The tongue ends below the 152 mm drum. The grip is above the +Y end.
    block("IndexArm", (31, 102, 12), (0, 94, -28), "Slate", 2.2)
    turned(
        "IndexLever",
        [
            (14.5, -22, "Graphite"),
            (16, -20.5, "Sapphire"),
            (16, -13, "Sapphire"),
            (14.5, -11.5, "Hardened"),
            (11, -11.5, "Hardened"),
            (11, 11, "GroundSteel"),
            (14, 11, "Hardened"),
            (16, 13, "Sapphire"),
            (16, 18, "Sapphire"),
            (15, 19, "Lapped"),
            (15, 20, "Graphite"),
            (16, 21, "Hardened"),
            *[
                (r, z + c, m)
                for c in range(26, 63, 4)
                for r, z, m in [
                    (16, -1.1, "Gunmetal"),
                    (15.25, -0.4, "Slate"),
                    (15.25, 0.4, "Graphite"),
                    (16, 1.1, "Gunmetal"),
                ]
            ],
            (16, 66, "Gunmetal"),
            (15, 67, "Lapped"),
            (15, 68, "Graphite"),
            (16, 69, "Sapphire"),
            (16, 72, "Sapphire"),
            (15, 73, "Hardened"),
            (11, 73, "Sapphire"),
            (10.6, 72.6, "Lapped"),
            (10, 72.6, "Indigo"),
            (9.6, 73, "Bronze"),
            (9, 73, "Bronze"),
            (8.6, 72.6, "Indigo"),
        ],
        (0, 135, 0),
    )
    block("LeverDatum", (3.2, 10, 0.2), (0, 135, 72.7), "Index", 0.08)


def cradle():
    block("Plinth", (208, 134, 12), (0, 0, -99), "Gunmetal", 2.6)
    block("PlinthStep", (202, 128, 4), (0, 0, -91), "Slate", 1.2)
    for side in (-1, 1):
        x = side * 86
        cheek = Part("TrunnionCheek")
        arc = polar(17, np.linspace(0, pi, 33))
        outline = np.vstack(([-47, -89], [47, -89], [47, -76], arc, [-47, -76]))
        # The cheeks have through journals. Both the bearing inner race
        # and the axle are concentric with the X joint at every tilt.
        a, b = cheek.loft(
            [
                (offset(outline, 1.1), -9, "Gunmetal"),
                (outline, -7.9, "Slate"),
                (outline, 7.9, "Gunmetal"),
                (offset(outline, 1.1), 9, "Slate"),
            ]
        )
        c, d = cheek.loft([(circle(6), -9, "Hardened"), (circle(6), 9, "Hardened")])
        cheek.cap(a, "Gunmetal", c)
        cheek.cap(b, "Gunmetal", d)
        # Section X,Y,Z maps to bench Y,Z,X.
        cheek.finish((x, 0, 0), rot=Matrix.Rotation(2 * pi / 3, 4, Vector((1, 1, 1))))
        axis = Matrix.Rotation(side * pi / 2, 4, "Y")
        turned(
            "IndexBearing",
            [
                (5.75, 0, "Hardened"),
                (15, 0, "Gunmetal"),
                (15, 2, "Hardened"),
                (14, 3, "Lapped"),
                (13, 3, "Sapphire"),
                (12.5, 3.5, "Indigo"),
                (10, 3.5, "Sapphire"),
                (9.5, 4, "Lapped"),
                (8, 4, "Bronze"),
                (7.5, 3.6, "Hardened"),
                (6, 3.6, "Hardened"),
                (5.75, 4, "Lapped"),
            ],
            (side * 95, 0, 0),
            rot=axis,
            hollow=True,
        )
        for y in (-55, 55):
            socket("Anchor", (x, y, -83))
        for y in (-1, 1):
            block(
                "BraceRib",
                (5, 6, 60),
                (side * 97.5, y * 24, -59),
                "Slate",
                1.1,
                rot=Matrix.Rotation(y * radians(17), 4, "X"),
            )
        for i in range(-5, 6):
            theta = radians(i * 10)
            block(
                "Scale",
                (0.24, 0.8, 4 if i % 2 == 0 else 2.4),
                (side * 95.1, 23 * sin(theta), -23 * cos(theta)),
                "Index" if i == 0 else "Aluminium",
                0.06,
                rot=Matrix.Rotation(theta, 4, "X"),
            )


def drum():
    turned(
        "Case",
        [
            (70, -22, "Graphite"),
            (73, -19, "Gunmetal"),
            (73, -16, "Gunmetal"),
            (75, -16, "Slate"),
            (76, -15, "GroundSteel"),
            (76, -10, "Gunmetal"),
            (75, -9, "Slate"),
            (75, -7.6, "Graphite"),
            (76, -6.6, "Hardened"),
            (76, -3.6, "Gunmetal"),
            (75.5, -3.1, "Slate"),
            (75.5, -1.1, "Sapphire"),
            (76, -0.6, "Hardened"),
            (76, 7.4, "Gunmetal"),
            (75.5, 7.9, "Slate"),
            (75.5, 9.4, "Graphite"),
            (76, 9.9, "Hardened"),
            (76, 15.4, "Gunmetal"),
            (75.4, 16, "Slate"),
            (69.8, 16, "Gunmetal"),
            (69.8, 0, "Graphite"),
            (64, 0, "CarrierBed"),
            (63.6, -0.25, "Hardened"),
            (63, -0.25, "Graphite"),
            (62.6, 0, "Slate"),
            (57, 0, "CarrierBed"),
            (56.8, -0.2, "Hardened"),
            (56.5, -0.2, "Graphite"),
            (56.3, 0, "CarrierBed"),
        ],
        count=224,
    )
    gear(28, "InternalRing28")
    retaining_flange()
    carrier_pin(TARGET, "Carrier", 5, 12)
    carrier_pin((0, 0, 0), "Central", 3.9, 16.8)
    for name, center in zip(("LeftIdler", "RightIdler"), IDLERS):
        carrier_pin(center, name, 5, 16)
        gear(10, name + "10", center)

    # A witness circle and two banks of graduations identify the open
    # station. They sit well below the 2 mm thrust surface.
    turned(
        "SeatWitness",
        [(19, 0, "Graphite"), (20.2, 0, "Slate"), (20.2, 0.1, "Lapped"), (19, 0.1, "Index")],
        TARGET,
        hollow=True,
    )
    for sign in (-1, 1):
        for i in range(-2, 3):
            theta = -pi / 2 + sign * radians(50 + i * 4)
            block(
                "IndexMark",
                (5 if i == 0 else 2.7, 0.75, 0.08),
                (*polar(41, theta), 0.04),
                "Index" if i == 0 else "GroundSteel",
                0.03,
                rot=Matrix.Rotation(theta, 4, "Z"),
            )
        axis = Matrix.Rotation(sign * pi / 2, 4, "Y")
        turned(
            "Trunnion",
            [
                (11, 0, "Hardened"),
                (11, 1.4, "Hardened"),
                (10.6, 1.8, "Lapped"),
                (5.5, 1.8, "Slate"),
                (5.5, 24.3, "GroundSteel"),
            ],
            (sign * 75, 0, 0),
            rot=axis,
        )
        # Moving pointer clears the stationary race by 0.3 mm.
        block("TiltPointer", (0.8, 2.5, 20), (sign * 99.7, 0, -10), "Index", 0.24)
        socket("AxleCap", (sign * 104.9, 0, 0), 0.8, rot=axis)
    block("Counterweight", LUG_SIZE, LUG_CENTER, "Bronze", 1.6)
    brace()


def dock():
    block("DockBase", (92, 86, 6), (0, 0, 3), "Gunmetal", 1.6)
    block("DockLand", (88, 82, 3), (0, 0, 7.5), "Slate", 0.9)
    turned(
        "Nest",
        [
            (36, 9, "Graphite"),
            (36, 10.6, "Gunmetal"),
            (35.4, 11.2, "Hardened"),
            (35.4, 14.4, "Sapphire"),
            (35, 14.8, "Lapped"),
            (33, 14.8, "Indigo"),
            (32.8, 14.6, "Bronze"),
            (32.2, 14.6, "Bronze"),
            (32, 14.8, "Lapped"),
            (29.5, 14.8, "Gunmetal"),
            (28.5, 13.8, "Hardened"),
            (28.5, 11.2, "Graphite"),
            (16, 11.2, "Graphite"),
            (15.2, 12, "Lapped"),
            (10, 12, "Hardened"),
            (9.8, 11.8, "Recess"),
            (9.2, 11.8, "Graphite"),
            (9, 12, "Bronze"),
            (4.9, 12, "Bronze"),
            (4.9, 18.5, "GroundSteel"),
            (4.4, 19, "Lapped"),
        ],
        count=128,
    )
    for x in (-36, 36):
        for y in (-32, 32):
            socket("DockBolt", (x, y, 13.5), 0.75)
    for i in range(10):
        a = 2 * pi * i / 10
        block(
            "NestTick",
            (2.3, 1.5 if not i else 0.75, 0.1),
            (*polar(30.8, a), 14.85),
            "Index" if not i else "Aluminium",
            0.04,
            rot=Matrix.Rotation(a, 4, "Z"),
        )


def export_obj(path, objects):
    # Preserve part names and loft order for tooth extraction.
    # One OBJ object, no MTL dependency, no importer-dependent axis conversion.
    with path.open("w", encoding="ascii") as f:
        f.write(f"# metres Z-up\no {path.stem}\n")
        start = 1
        for obj in objects:
            f.write(f"g {obj.name}\n")
            for v in obj.data.vertices:
                x, y, z = obj.matrix_world @ v.co
                f.write(f"v {x:.10f} {y:.10f} {z:.10f}\n")
            for face in obj.data.polygons:
                a, b, c = face.vertices
                f.write(f"f {start + a} {start + b} {start + c}\n")
            start += len(obj.data.vertices)
    # Test the actual file after decimal serialization, including winding.
    bm = bmesh.new()
    verts = []
    for line in path.read_text().splitlines():
        kind, *fields = line.split()
        if kind == "v":
            verts.append(bm.verts.new(tuple(map(float, fields))))
        elif kind == "f":
            bm.faces.new([verts[int(i) - 1] for i in fields])
    bm.normal_update()
    volume = check(bm, path.name)
    print(f"{path.name}  non-manifold=0  volume={volume * 1e6:.5f} cm^3  triangles={len(bm.faces)}")
    bm.free()


def export(name):
    from pxr import Usd, UsdGeom, UsdShade

    bpy.context.view_layer.update()
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if name != "g1_gear_dock":
        export_obj(ROOT / "meshes" / (name + ".obj"), objects)
    path = ROOT / "usd" / (name + ".usd")
    bpy.ops.wm.usd_export(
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
    stage = Usd.Stage.Open(str(path))
    assert stage.GetDefaultPrim().GetPath() == "/Asset"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z"
    cache = UsdGeom.XformCache()
    points, materials = [], []
    parts = {o.name.replace(".", "_"): o for o in objects}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mat = cache.GetLocalToWorldTransform(prim)
            obj = parts.pop(prim.GetParent().GetName())
            geometry = UsdGeom.Mesh(prim)
            world = [mat.Transform(p) for p in geometry.GetPointsAttr().Get()]
            model = [tuple(obj.matrix_world @ v.co) for v in obj.data.vertices]
            assert np.allclose(world, model, atol=1e-7, rtol=0), obj.name
            indices = np.asarray(geometry.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            assert np.array_equal(indices, [tuple(f.vertices) for f in obj.data.polygons]), obj.name
            points.extend(world)
        if prim.IsA(UsdShade.Material):
            surface, _, _ = UsdShade.Material(prim).ComputeSurfaceSource()
            assert surface.GetIdAttr().Get() == "UsdPreviewSurface", prim.GetPath()
            for channel in ("diffuseColor", "metallic", "roughness"):
                assert surface.GetInput(channel).Get() is not None, (prim.GetPath(), channel)
            materials.append(prim.GetName())
    assert not parts and len(materials) > 1
    assert not stage.GetRootLayer().GetExternalReferences()
    xyz = np.array(points)
    print(
        path.name,
        len(materials),
        "PBR finishes, bounds mm",
        np.round(np.array([xyz.min(0), xyz.max(0)]) * 1000, 4),
    )


def verify_fit():
    """Test the serialized contours including the narrow end of each top chamfer."""

    @cache
    def sections(asset):
        obj = (ROOT / "meshes" / f"g1_{asset}.obj").read_text(encoding="ascii")
        result = {}
        for section in obj.split("\ng ")[1:]:
            group, points = section.split("\nf ", 1)[0].split("\n", 1)
            result[group] = 1000 * np.fromstring(points.replace("v ", ""), sep=" ").reshape(-1, 3)
        return result

    def loops(asset, group, n):
        xyz = sections(asset)[group][: 3 * n * 44].reshape(3, -1, 3)
        assert np.allclose(xyz[:, :, 2], np.array([2, 15.4, 16])[:, None], atol=1e-4)
        return xyz[:, :, :2]

    def crosses(a, b):
        # Test actual edge intersections, first pruning disjoint bounding boxes.
        def cross(u, v):
            return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        a1, b1 = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
        pairs = np.ones((len(a), len(b)), dtype=bool)
        for k in range(2):
            pairs &= np.minimum(a, a1)[:, k, None] <= np.maximum(b, b1)[:, k]
            pairs &= np.maximum(a, a1)[:, k, None] >= np.minimum(b, b1)[:, k]
        i, j = np.nonzero(pairs)
        u, v, d = a1[i] - a[i], b1[j] - b[j], b[j] - a[i]
        det, s, t = cross(u, v), cross(d, v), cross(d, u)
        return np.any((s * (s - det) < 0) & (t * (t - det) < 0))

    sun = loops("sun_gear", "Sun8", 8)
    planet = loops("planet_gear", "Planet10", 10)
    ring = loops("gearbox_drum", "InternalRing28", 28)
    seated = planet + TARGET[:2]
    for name, mate in (("sun", sun), ("ring", ring)):
        assert all(not crosses(a, b) for a, b in zip(seated, mate))
        # Backlash is the full pitch-line travel between opposite flank
        # contacts. A single normal gap is smaller by cos(20 deg) / 2.
        travel = 0
        for sign in (-1, 1):
            lo, hi = 0, pi / 10
            for _ in range(22):
                mid = (lo + hi) / 2
                if crosses(spin(planet[0], sign * mid) + TARGET[:2], mate[0]):
                    hi = mid
                else:
                    lo = mid
            travel += lo * 22.5
        print(f"{name}: no penetration at 0 deg, pitch-line backlash {travel:.5f} mm")
        assert abs(travel - 0.90) < 0.0001

    left = loops("gearbox_drum", "LeftIdler10", 10)
    right = loops("gearbox_drum", "RightIdler10", 10)
    for gear, center in zip((seated, left, right), (TARGET, *IDLERS)):
        jammed = spin(gear[0] - center[:2], pi / 10) + center[:2]
        assert not crosses(gear[0], ring[0]) and crosses(jammed, ring[2])
        for theta in (-0.6, 0, 0.6):
            assert not crosses(gear[0], spin(sun[0], radians(theta)))
            assert crosses(jammed, spin(sun[2], radians(theta)))
    moving = sections("gearbox_drum")
    flange = moving["RetainingFlange"]
    assert np.allclose(moving["CarrierPin"][:, :2].mean(0), TARGET[:2], atol=1e-4)
    assert not crosses(seated[0], left[0]) and not crosses(seated[0], right[0])
    sweep = np.linalg.norm(flange[:, :2] - TARGET[:2], axis=1).min() - np.linalg.norm(planet[0], axis=1).max()
    pad = 48 - 31 / 2 - flange[:, 2].max()
    assert sweep > 1.49 and abs(pad - 14.5) < 1e-4
    print(f"All three stations passed. Flange reserve {sweep:.2f} mm, jaw clearance {pad:.2f} mm")

    fixed = sections("trunnion_cradle")
    bench = fixed["Plinth"][:, 2].min()
    step = fixed["PlinthStep"][:, 2].max()
    assert abs(bench + 105) < 1e-4
    lug = moving["Counterweight"]
    drum = np.vstack(list(moving.values()))
    # Only the plinth and step span the lug. The cheeks start at |x|=77.
    assert np.abs(lug[:, 0]).max() + 20 < 77
    for tilt in range(5, 46):
        up = np.array([0, sin(radians(tilt)), cos(radians(tilt))])
        low, lug_low = (drum @ up).min(), (lug @ up).min()
        assert low - step >= 20 and lug_low - step >= 20
    print(
        f"45 deg: drum/bench {low - bench:.2f} mm, lug/bench {lug_low - bench:.2f} mm, "
        f"lug/plinth {lug_low - step:.2f} mm"
    )


def main():
    for folder in ("meshes", "usd"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    reset()
    gear(10, "Planet10", stem=True)
    export("g1_planet_gear")
    reset()
    gear(8, "Sun8")
    export("g1_sun_gear")
    reset()
    cradle()
    export("g1_trunnion_cradle")
    reset()
    drum()
    export("g1_gearbox_drum")
    reset()
    dock()
    export("g1_gear_dock")
    verify_fit()


if __name__ == "__main__":
    main()
