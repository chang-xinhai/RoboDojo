"""F5 blind sliding joint. Frames are right handed, +X into the mortise.

All three joint origins coincide at the front aperture centre before the
lateral stroke. At lock the tenon and key are translated by +40s and -16s
in Y, s = slide_dir. Stand origin is on the table under the pickup TCP.
Dimensions in the cutting lists are mm. Public poses and meshes use metres.

The Blender author and Newton use the same solids. The OBJ skin owns tactile
detail, including the recessed grip flutes. Only the fixed, compliant black
brushes are optical proxies. They must never seal the rigid collision mouth.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import atan, cos, pi, radians, sin, tan
from pathlib import Path

import numpy as np

MOUTH = (0.345, 0.0, 0.910)
TABLE_Z = 0.750
STROKE = 0.040
KEY_OFFSET = 0.016
TENON_TCP = np.array([-0.025, 0.0, 0.008])
WEDGE_TCP = np.array([-0.085, 0.0, 0.0])
PICKUP_HEIGHT = 0.044
MESH_DIR = Path(__file__).resolve().parents[3] / "assets" / "meshes"
FLARE = radians(15)
TAPER = radians(3)
CAM = 0.5  # axial retreat per mm of lateral return
GUIDE_Y = 16 + 14.75
RAIL_GAP = 0.1  # vertical stock allowance per flank
MATERIALS = {
    # Linear RGB, metallic, roughness, IR albedo
    "BlackSteel": ((0.044, 0.053, 0.064), 0.78, 0.31, 0.21),
    "Graphite": ((0.095, 0.107, 0.120), 0.71, 0.32, 0.30),
    "Ebony": ((0.058, 0.030, 0.021), 0.03, 0.43, 0.20),
    "Brass": ((0.83, 0.476, 0.137), 0.89, 0.27, 0.59),
    "Maple": ((0.79, 0.414, 0.134), 0.02, 0.36, 0.65),
    "Silver": ((0.67, 0.72, 0.76), 0.86, 0.27, 0.70),
    "Crimson": ((0.45, 0.029, 0.017), 0.63, 0.31, 0.35),
    "Walnut": ((0.25, 0.073, 0.028), 0.02, 0.39, 0.38),
    "Flute": ((0.13, 0.146, 0.156), 0.72, 0.33, 0.34),
    "Brush": ((0.002, 0.002, 0.002), 0.0, 1.0, 0.02),
}


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple
    size: tuple
    basis: tuple = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    mu: float = 0.4

    def corners(self):
        signs = np.array([[1 if i & (1 << j) else -1 for j in range(3)] for i in range(8)])
        return self.center + (signs * (np.array(self.size) / 2)) @ np.transpose(self.basis)


def block(name, x, y, z, mu=0.4):
    bounds = np.array([sorted(x), sorted(y), sorted(z)])
    return Box(name, tuple(bounds.mean(1)), tuple(np.ptp(bounds, axis=1)), mu=mu)


def _direction(s):
    if s not in (-1, 1):
        raise ValueError("slide_dir must be +1 or -1")
    return s


def _rails():
    """Two continuous skewed inclined planes. No staircase or virtual latch.

    At either flank |z| = 14.1 + tan(15 deg) * (x - 86 - (y - 64)/2).
    A pull with free Y therefore cams the unkeyed part back to the opening.
    With the cheek blocked, first contact is at 0.1 / tan(15 deg) axial play.
    """
    a = atan(CAM)
    u, v = np.array([cos(a), -sin(a), 0]), np.array([sin(a), cos(a), 0])
    pitch = atan(tan(FLARE) / cos(a))
    for side in (-1, 1):
        ez = np.array([0, 0, side])
        along = cos(pitch) * u + sin(pitch) * ez
        normal = -sin(pitch) * u + cos(pitch) * ez
        rot = np.column_stack((along, side * v, normal))
        span = 39.5 / cos(a)
        tip = np.array([86, 64, side * (14 + RAIL_GAP)])
        ctr = tip - 11.5 * along + (10 - span) * v / 2 + 4.75 * normal
        yield Box("undercut", tuple(ctr), (23, span + 10, 9.5), tuple(map(tuple, rot)), 0.06)


def mortise_boxes(slide_dir, dz_mm=0.0):
    """The portal feet stay on the table when the beam height changes."""
    s = _direction(slide_dir)
    floor = -160 - dz_mm
    b = [
        block("cap", (0, 115), (-140, 140), (25, 50)),
        block("sill", (0, 115), (-140, 140), (-25, -18)),
        block("back", (94, 115), (-105, 105), (-18, 25), 0.09),
        block("lintel", (0, 25), (-105, 105), (18, 25)),
        block("key bed", (2, 44), (-32, 32), (-18, -16.5), 0.24),
        block("lower liner", (44, 94), (-105, 105), (-18, -16), 0.08),
        block("upper liner", (44, 94), (-105, 105), (16, 25), 0.08),
        block("rest", (68, 94), (-34, 70.5), (-16, -14), 0.06),
        block("anti lift", (68, 94), (-34, 70.5), (14.1, 16), 0.06),
        block("blind wall", (44, 94), (-105, -34), (-16, 16)),
        block("stop shoe", (88, 94), (-34, -32.5), (-6, 6), 0.12),
        block("return fence", (26, 84.5), (-34, -32), (-5, 5), 0.08),
        block("end stop", (44, 94), (70.5, 105), (-16, 16), 0.12),
    ]
    for d in (-1, 1):
        def band(a, c):
            return (d * a, d * c)

        b.extend([
            block("cheek", (0, 115), band(105, 140), (-18, 25)),
            block("jamb", (0, 25), band(48.5, 105), (-18, 18)),
            block("neck shelf", (0, 25), band(32, 48.5), (-18, -5), 0.08),
            block("neck keeper", (0, 25), band(32, 48.5), (5.4, 18), 0.08),
            block("key guide", (0.4, 42), band(GUIDE_Y, 32), (-16.5, -9.8), 0.52),
            block("key roof", (32, 42), band(25.8, 32), (-9.8, -9), 0.35),
            block("key depth stop", (42, 44), band(25.8, 32), (-16.5, -9), 0.4),
            block("foot", (4, 111), band(105, 137), (floor, floor + 10)),
            block("capital", (8, 107), band(108, 134), (-33, -25)),
        ])
        for x in (13, 84):
            b.append(block("column", (x, x + 18), band(112, 130), (floor + 10, -33)))
    b.extend(_rails())
    if s == 1:
        return b
    # Reflect both world and local Y to preserve SO(3) for Warp.
    m = np.diag([1, -1, 1])
    return [Box(p.name, tuple(m @ p.center), p.size, tuple(map(tuple, m @ p.basis @ m)), p.mu) for p in b]


def brushes():
    """Opaque pile across the two neck reliefs and inside the 25 mm throat."""
    return [
        block("pile", (24.7, 24.9), (-32, 32), (-18, 18)),
        *(block("pile", (0.1, 0.3), (d * 32, d * 48.5), (-5, 5.4)) for d in (-1, 1)),
    ]


def tenon_boxes():
    b = [
        block("grip", (-58, -6), (-18, 18), (-22, 22), 0.55),
        block("locking cheek", (-6, -1.8), (-40.75, 40.75), (-18, 16), 0.08),
        block("bearing edge", (-1.8, -1), (-41.25, 41.25), (-18, 16), 0.08),
        block("neck", (-1, 62), (-7, 7), (-5, 5), 0.08),
        block("core", (62, 86), (-24, 24), (-7, 7), 0.06),
        block("pilot", (85, 94), (-30.5, 30.5), (-5, 5), 0.08),
    ]
    for d in (-1, 1):
        c, s = cos(FLARE), d * sin(FLARE)
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        length = 26 / c
        ctr = np.array([86, 0, d * 14]) - rot @ [length / 2, 0, d * 4.75]
        b.append(Box("maple flank", tuple(ctr), (length, 48, 9.5), tuple(map(tuple, rot)), 0.06))
    return b


def wedge_boxes():
    # A parallel lead follows the ground 3-degree faces. A full-length linear
    # taper between these widths would instead have a 2.09-degree half-angle.
    b = [
        block("grip", (-96, -66), (-16, 16), (-22, 22), 0.55),
        block("tang", (-66, -6), (-6, 6), (-16.5, -10), 0.45),
        block("heel", (-6, 1), (-14.75, 14.75), (-16.5, -10), 0.48),
        block("blade", (1, 42), (-13, 13), (-16.5, -10), 0.44),
    ]
    for d in (-1, 1):
        c, s = cos(TAPER), d * sin(TAPER)
        rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        length = 1.75 / sin(TAPER)
        ctr = np.array([1, d * 14.75, -13.25]) + rot @ [length / 2, -d, 0]
        b.append(Box("ground face", tuple(ctr), (length, 2, 6.5), tuple(map(tuple, rot)), 0.48))
    return b


def stand_boxes():
    b = [
        block("base", (-39, 116), (-29, 29), (0, 7)),
        block("saddle", (-32, 18), (-13, 13), (7, 22)),
        block("key rest", (73, 88), (-10, 10), (7, 27.5)),
    ]
    for d in (-1, 1):
        b.append(block("head rest", (99, 111), (17 * d, 22 * d), (7, 30)))
    return b


def box_skin(boxes):
    """Boundary quads of the union of axis-aligned stock. Weld, omit buried caps."""
    lo, hi = np.array([(np.subtract(p.center, np.divide(p.size, 2)),
                        np.add(p.center, np.divide(p.size, 2))) for p in boxes]).transpose(1, 0, 2)
    axes = [np.unique(np.round(np.r_[lo[:, j], hi[:, j]], 8)) for j in range(3)]
    cells = np.zeros(tuple(len(a) - 1 for a in axes), dtype=bool)
    for p, q in zip(lo.round(8), hi.round(8)):
        cells[tuple(slice(a.searchsorted(x), a.searchsorted(y)) for a, x, y in zip(axes, p, q))] = True
    verts, faces = {}, []
    for j in range(3):
        diff = np.diff(cells.astype(np.int8), axis=j, prepend=0, append=0)
        indices = np.argwhere(diff)
        a, b = np.eye(3, dtype=int)[[(j + 1) % 3, (j + 2) % 3]]
        for idx in indices:
            quad = []
            for k in (idx, idx + a, idx + a + b, idx + b):
                v = tuple(axis[i] for axis, i in zip(axes, k))
                quad.append(verts.setdefault(v, len(verts)))
            faces.append(quad if diff[tuple(idx)] < 0 else quad[::-1])
    return list(verts), faces


def finish(part, point, normal):
    """Flush material boundaries. Used by the Blender and Newton renderers."""
    x, y, z = point
    y = abs(y)
    if part == "mortise":
        if z < -25.01:
            if -38.5 < z < -33 or 117 < y < 119:
                return "Brass"
            return "Graphite" if z < -145 or z > -33 else "BlackSteel"
        if z > 49.5 or x < 0.5 or y > 139.5 or x > 114.5:
            if 122 < y < 125 or 133 < y < 134 or (z > 49 and 6 < x < 7):
                return "Brass"
            if x < 0.5 and y < 39 and -22 < z < 22:
                if (35 < y < 36.5 and abs(z) < 21) or (19.5 < abs(z) < 21 and y < 36.5):
                    return "Brass"
                return "BlackSteel"
            return "Ebony" if y < 122 and (x < 1 or z > 49.5) else "Graphite"
        return "BlackSteel" if y > 105 else "Brush"
    if part == "stand":
        if 5 < z < 6 or (z > 21.9 and abs(normal[2]) > 0.9):
            return "Brass"
        return "Graphite" if z > 7 else "BlackSteel"
    tenon = part == "tenon"
    x0, end, w, z0 = (-58, -6, 18, 8) if tenon else (-96, -66, 16, 0)
    if x <= end + 1e-5:
        if y > w - 1.1 and y < w - 0.045 and abs(normal[1]) > 0.15 and abs(z - z0) < 10:
            return "Flute" if tenon else "Walnut"
        if x0 + 2 < x < x0 + 4 or end - 4 < x < end - 2:
            return "Brass"
        return "Silver" if tenon else "Crimson"
    if tenon:
        if -6 < x < -1 and y > 36:
            return "Brass"
        return "Maple"
    return "Brass" if x > 23 or x < -6 else "Walnut"


def _transform(position, rotation):
    import warp as wp
    from ...robot.kinematics import matrix_to_quat_xyzw

    return wp.transform(wp.vec3(*position), wp.quat(*matrix_to_quat_xyzw(np.asarray(rotation))))


def _colliders(builder, body, parts):
    import newton

    for p in parts:
        cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu=p.mu, ke=40000.0, kd=250.0, restitution=0.0,
            margin=0.0, gap=0.0, has_shape_collision=True, has_particle_collision=False,
        )
        hx, hy, hz = np.multiply(p.size, 0.0005)
        builder.add_shape_box(body, xform=_transform(np.multiply(p.center, 0.001), p.basis),
                              hx=hx, hy=hy, hz=hz, cfg=cfg)


def _fixed(builder, position, rotation):
    pose = _transform(position, rotation)
    body = builder.add_link(xform=pose)
    joint = builder.add_joint_fixed(parent=-1, child=body, parent_xform=pose)
    builder.add_articulation([joint])
    return body


@lru_cache(maxsize=5)
def _mesh(name):
    import trimesh

    if name == "stand":
        vertices, quads = box_skin(stand_boxes())
        mesh = trimesh.Trimesh(np.multiply(vertices, 0.001), quads, process=False)
    else:
        mesh = trimesh.load_mesh(MESH_DIR / (name + ".obj"), process=False)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError(f"Expected one closed, outward-wound F5 mesh: {name}")
    return mesh


def _skin(body, mesh, part):
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    groups = {}
    for i, (point, normal) in enumerate(zip(mesh.triangles_center * 1000, mesh.face_normals)):
        groups.setdefault(finish(part, point, normal), []).append(i)
    visuals = []
    for name, indices in groups.items():
        color, _, _, ir = MATERIALS[name]
        used, triangles = np.unique(faces[indices], return_inverse=True)
        visuals.append(dict(body=body, kind="mesh", vertices=vertices[used],
                            faces=triangles.reshape(-1, 3).astype(np.int32), color=color, ir_albedo=ir))
    return (vertices, faces), visuals


def add_mortise_beam(builder, origin, rotation, slide_dir, table_z=TABLE_Z):
    """Fixed portal. Origin is the mouth centre. Only yaw and translation vary."""
    dz = origin[2] - table_z - 0.160
    parts = mortise_boxes(slide_dir, dz * 1000)
    tag = "pos_y" if slide_dir > 0 else "neg_y"
    mesh = _mesh("f5_mortise_" + tag).copy()
    # Keep the 10 mm sole and the machined head rigid. Only the posts telescope.
    z = mesh.vertices[:, 2]
    mesh.vertices[:, 2] -= dz * np.clip((-z - 0.033) / 0.117, 0, 1)
    body = _fixed(builder, origin, rotation)
    _colliders(builder, body, parts)
    triangles, visuals = _skin(body, mesh, "mortise")
    color, _, _, ir = MATERIALS["Brush"]
    for p in brushes():
        visuals.append(dict(body=body, kind="box", local_xyz=tuple(np.multiply(p.center, 0.001)),
                            half=tuple(np.multiply(p.size, 0.0005)), color=color, ir_albedo=ir))
    return body, triangles, visuals


def add_staging_stand(builder, position, rotation):
    body = _fixed(builder, position, rotation)
    _colliders(builder, body, stand_boxes())
    return body, *_skin(body, _mesh("stand"), "stand")


def _moving(builder, position, rotation, part, name, boxes, mass, insert_mass=0.0):
    import warp as wp

    mesh = _mesh(name)
    # Effective density for the timber and hollow grip. An internal brass
    # pilot insert puts the released tenon's COM over the neck shelf.
    inertia = mesh.moment_inertia * (mass / mesh.volume)
    com = mesh.center_mass.copy()
    if insert_mass:
        span = np.array([0.007, 0.046, 0.008])
        delta = np.array([0.0895, 0.0, 0.0]) - com
        inertia += insert_mass / 12 * np.diag(span @ span - span**2)
        inertia += (mass * insert_mass / (mass + insert_mass)) * (
            (delta @ delta) * np.eye(3) - np.outer(delta, delta)
        )
        mass += insert_mass
        com += delta * (insert_mass / mass)
    body = builder.add_body(xform=_transform(position, rotation), mass=mass,
                            com=wp.vec3(*com), inertia=wp.mat33(*inertia.ravel()))
    _colliders(builder, body, boxes)
    return body, *_skin(body, mesh, part)


def add_dovetail_tenon(builder, position, rotation):
    return _moving(builder, position, rotation, "tenon", "f5_dovetail_tenon", tenon_boxes(), 0.116, 0.018)


def add_locking_wedge(builder, position, rotation):
    return _moving(builder, position, rotation, "wedge", "f5_locking_wedge", wedge_boxes(), 0.062)


def sample_layout(config, level, seed):
    """Sample poses from task.yaml. The hidden bit cannot affect any visible draw."""
    bounds = config["difficulty"][level]
    workspace = config["workspace"]
    rng = np.random.default_rng(seed)

    def sample(xyz, prefix):
        xy = bounds[prefix + "_xy_mm"] * 0.001
        yaw = radians(bounds[prefix + "_yaw_deg"]) * rng.uniform(-1, 1)
        r = np.array([[cos(yaw), -sin(yaw), 0], [sin(yaw), cos(yaw), 0], [0, 0, 1]])
        p = np.array(xyz, dtype=float)
        p[:2] += rng.uniform(-xy, xy, 2)
        return p, r

    p, r = sample(workspace["mouth_xyz_m"], "mortise")
    p[2] += rng.uniform(-1, 1) * bounds["dz_mm"] * 0.001
    layout = {"mortise": (p, r)}
    for part, offset in (("tenon", TENON_TCP), ("wedge", WEDGE_TCP)):
        p, r = sample(workspace[part + "_stand_xyz_m"], "staging")
        layout[part + "_stand"] = (p, r)
        layout[part] = (p + r @ [-offset[0], 0, PICKUP_HEIGHT], r)
    layout["slide_dir"] = int(rng.choice(config["randomization"]["slide_dir"]))
    return layout


def add_assets(builder, layout):
    """Build two free workpieces and the three fixed links. Return G7 triples."""
    return {
        "mortise": add_mortise_beam(builder, *layout["mortise"], layout["slide_dir"]),
        "tenon_stand": add_staging_stand(builder, *layout["tenon_stand"]),
        "wedge_stand": add_staging_stand(builder, *layout["wedge_stand"]),
        "tenon": add_dovetail_tenon(builder, *layout["tenon"]),
        "wedge": add_locking_wedge(builder, *layout["wedge"]),
    }


def pull_wrench(rotation, force_n=20.0):
    """World force then moment at tenon COM. Add to body_f each physics tick.

    Keep the grasp level and allow lateral return. A fixture that constrains
    Y instead of allowing it to slide would itself substitute for the key.
    """
    return np.r_[-force_n * np.asarray(rotation)[:, 0], np.zeros(3)]


def pull_displacement_m(rotation, start_xyz, trajectory_xyz):
    """Peak outward travel relative to the pre-load pose, including transients."""
    delta = np.asarray(start_xyz) - np.asarray(trajectory_xyz)
    return float(np.max(delta @ np.asarray(rotation)[:, 0], initial=0.0))
