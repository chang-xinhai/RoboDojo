"""F5 blind sliding joint. Frames are right handed, +X into the mortise.

All three joint origins coincide at the front aperture centre before the
lateral stroke. At lock the tenon and key are translated by +40s and -16s
in Y, s = slide_dir. Stand origin is on the table under the pickup TCP.
Dimensions in the cutting lists are mm. Public poses and meshes use metres.

The handed mortise OBJs are tactile skins only. Both RGB and IR use one
unreflected exterior, including the optical seal. Newton contacts come
exclusively from the cutting lists, never from a render mesh.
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
MORTISE_USD = MESH_DIR.parent / "usd" / "f5_mortise_beam.usd"
FLARE = radians(15)
TAPER = radians(3)
CAM = 0.5  # axial retreat per mm of lateral return
GUIDE_Y = 16 + 14.75
RAIL_GAP = 0.1  # vertical stock allowance per flank
MATERIALS = {
    # Linear RGB, metallic, roughness, IR albedo
    "Oak": ((0.58, 0.37, 0.17), 0.02, 0.45, 0.58),
    "Maple": ((0.84, 0.62, 0.34), 0.02, 0.38, 0.65),
    "Walnut": ((0.18, 0.056, 0.022), 0.02, 0.42, 0.32),
    "Brass": ((0.88, 0.60, 0.16), 0.88, 0.27, 0.59),
    "Crimson": ((0.55, 0.05, 0.04), 0.58, 0.30, 0.35),
    "Silver": ((0.81, 0.85, 0.89), 0.65, 0.24, 0.70),
    "Steel": ((0.38, 0.43, 0.49), 0.81, 0.31, 0.51),
    "Gunmetal": ((0.091, 0.118, 0.152), 0.70, 0.36, 0.30),
    "Flute": ((0.048, 0.061, 0.078), 0.58, 0.38, 0.28),
    "Recess": ((0.015, 0.018, 0.023), 0.28, 0.51, 0.14),
    "Brush": ((0.0, 0.0, 0.0), 0.0, 1.0, 0.02),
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
    """Continuous optical backing across both neck reliefs and the throat.

    The front surface sits at 24.8 mm. This never enters _colliders.
    """
    return [block("pile", (24.8, 25), (-48.5, 48.5), (-18, 18))]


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


@lru_cache(maxsize=6)
def _mesh(name):
    import trimesh

    mesh = trimesh.load_mesh(MESH_DIR / (name + ".obj"), process=False, maintain_order=True)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError(f"Expected one closed, outward-wound F5 mesh: {name}")
    return mesh


@lru_cache(maxsize=4)
def _finishes(name):
    """OBJ face groups are contiguous material runs, shared with USD subsets.

    Keep a single indexed solid for touch. No MTL sidecar or colour inference
    from triangle centroids is needed at runtime.
    """
    groups = []
    start = 0
    data = (MESH_DIR / (name + ".obj")).read_bytes()
    for group in data.split(b"\ng ")[1:]:
        label, _, faces = group.partition(b"\n")
        stop = start + faces.count(b"f ")
        groups.append((label.decode("ascii"), slice(start, stop)))
        start = stop
    if start != len(_mesh(name).faces):
        raise ValueError(f"Missing F5 material groups: {name}")
    return groups


def _triangles(mesh):
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


def _skin(body, mesh, name):
    vertices, faces = _triangles(mesh)
    visuals = []
    for material, indices in _finishes(name):
        color, _, _, ir = MATERIALS[material]
        used, triangles = np.unique(faces[indices], return_inverse=True)
        visuals.append(dict(body=body, kind="mesh", vertices=vertices[used],
                            faces=triangles.reshape(-1, 3).astype(np.int32), color=color, ir_albedo=ir))
    return (vertices, faces), visuals


def _portal_mesh(name, dz):
    # Keep the 10 mm sole and machined head rigid. Only the posts telescope.
    mesh = _mesh(name).copy()
    z = mesh.vertices[:, 2]
    mesh.vertices[:, 2] -= dz * np.clip((-z - 0.033) / 0.117, 0, 1)
    return mesh


def add_mortise_beam(builder, origin, rotation, slide_dir, table_z=TABLE_Z):
    """Only contacts and the tactile triangle soup may depend on handedness."""
    dz = origin[2] - table_z - 0.160
    parts = mortise_boxes(slide_dir, dz * 1000)
    body = _fixed(builder, origin, rotation)
    _colliders(builder, body, parts)
    touch = _portal_mesh("f5_mortise_pos_y" if slide_dir > 0 else "f5_mortise_neg_y", dz)
    exterior = MORTISE_USD.stem
    _, visuals = _skin(body, _portal_mesh(exterior, dz), exterior)
    color, _, _, ir = MATERIALS["Brush"]
    for p in brushes():
        visuals.append(dict(body=body, kind="box", local_xyz=tuple(np.multiply(p.center, 0.001)),
                            half=tuple(np.multiply(p.size, 0.0005)), color=color, ir_albedo=ir))
    return body, _triangles(touch), visuals


def add_staging_stand(builder, position, rotation):
    body = _fixed(builder, position, rotation)
    _colliders(builder, body, stand_boxes())
    return body, *_skin(body, _mesh("f5_staging_stand"), "f5_staging_stand")


# Freeze the v1 mass properties in local SI units. These are the original OBJ
# integrals after the tenon's 116 g stock + 18 g pilot parallel-axis update.
# Decorative milling and retessellation must not move either physical COM.
# Inertia order is xx, yy, zz, xy, xz, yz about the COM.
def _moving(builder, position, rotation, name, boxes, mass, com, inertia):
    import warp as wp

    xx, yy, zz, xy, xz, yz = inertia
    body = builder.add_body(xform=_transform(position, rotation), mass=mass, com=wp.vec3(*com),
                            inertia=wp.mat33(xx, xy, xz, xy, yy, yz, xz, yz, zz))
    _colliders(builder, body, boxes)
    return body, *_skin(body, _mesh(name), name)


def add_dovetail_tenon(builder, position, rotation):
    return _moving(
        builder, position, rotation, "f5_dovetail_tenon", tenon_boxes(), 0.134,
        (0.012362414293985137, -4.1610640243017533e-13, -0.00010273651328685231),
        (3.659505477378548e-05, 0.0003979953972950019, 0.00040751078299997533,
         -3.883587319196556e-15, -2.724294489543587e-07, 5.427621678591773e-13),
    )


def add_locking_wedge(builder, position, rotation):
    return _moving(
        builder, position, rotation, "f5_locking_wedge", wedge_boxes(), 0.135,
        (-0.06177139553337503, -3.8080084596214304e-12, -0.0031961158047160015),
        (3.106945031700422e-05, 0.00021360436140375482, 0.00020278692743577444,
         -1.7252525750437714e-14, 2.604858447227134e-05, -2.566352247260454e-14),
    )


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
