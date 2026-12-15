"""F1 geometry and contact proxies in metres, with the drawing helpers in mm.

+X runs from the paint into the engine bay. The bolt frame sits at the grasp
TCP, with +Z towards the pilot. Every builder returns (body, tactile triangles,
visuals). The two light seals belong to the optical scene only.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from math import cos, pi, sin, sqrt
from pathlib import Path

import newton
import numpy as np
import trimesh
import warp as wp

MESH_DIR = Path(__file__).resolve().parents[3] / "assets" / "meshes"
TABLE_Z = 0.750
FAIRING_ORIGIN = (0.380, 0.000, 0.910)
FAIRING_X, _, SLOT_Z = FAIRING_ORIGIN
SLOT_Y = 0.020
SLOT_OFFSETS_Z = (0.032, 0.0, -0.032)
SLOT_OFFSETS_Y = (SLOT_Y,) * len(SLOT_OFFSETS_Z)
SLOT_CENTERS = tuple((0.0, SLOT_Y, z) for z in SLOT_OFFSETS_Z)
WALL_THICKNESS = 0.006
BORE_DIAMETER = 0.016
BOSS_BASE_X = 0.0115
BOSS_HEIGHT = 0.0065
BOSS_BORE_DIAMETER = 0.014
# A 12 mm AF hex is entirely inside a 14 mm bore. Allow 1 mm per flat.
HEX_FLATS_M = 0.016
DUMMY_RADIUS = 0.0064
WRONG_STOP_X = 0.015

# Axis segments in FAIRING coordinates. Body-local mesh origin is the lower T.
BRAKE_RADIUS = 0.004
BRAKE_SEGMENTS = (
    ((0.034, -0.016, -0.062), (0.034, -0.016, 0.055)),
    ((0.034, -0.065, -0.062), (0.034, 0.045, -0.062)),
)
BRAKE_OFFSET = np.array(BRAKE_SEGMENTS[0][0])
BRAKE_LINE_X, BRAKE_LINE_Y, BRAKE_LINE_Z = np.array(FAIRING_ORIGIN) + BRAKE_OFFSET
MAX_BRAKE_LINE_FORCE_N = 2.5
BRAKE_CHECK_HZ = 250
PULL_OUT_RETENTION_N = 15.0

THREAD_PITCH_M = 0.0036
REQUIRED_TURNS = 2.0
ENGAGE_GRIP_X = -0.029
SEATED_GRIP_X = -0.020
SEATING_TURNS = (SEATED_GRIP_X - ENGAGE_GRIP_X) / THREAD_PITCH_M
TRAY_ORIGIN = (0.300, -0.260, TABLE_Z)
KEEPER_TOP_Z = 0.033
BOLT_HEAD_Z = (-0.013, 0.017)
BOLT_FLANGE_Z = (0.017, 0.020)
BOLT_FLANGE_RADIUS = 0.012
BOLT_TIP_Z = 0.044
BOLT_SHAFT_RADIUS = 0.006
STUD_GRIP_HALF = (0.009, 0.009, 0.015)
STUD_SHAFT_LENGTH = 0.024
STUD_GUIDE_RADIUS = 0.0059  # smooth MJWarp envelope inside the thread crests
STUD_GRIP_Z = TABLE_Z + KEEPER_TOP_Z + BOLT_FLANGE_Z[1]
STUD_ORIGIN = (*TRAY_ORIGIN[:2], STUD_GRIP_Z)
BOLT_ORIGIN = STUD_ORIGIN
BOLT_GRIP_HALF = STUD_GRIP_HALF
BOLT_GRIP_Z = STUD_GRIP_Z
BOLT_SHAFT_LENGTH = STUD_SHAFT_LENGTH
BOLT_GUIDE_RADIUS = STUD_GUIDE_RADIUS
GRASP_WIDTH = 2 * STUD_GRIP_HALF[1]
STUD_CROSSBAR_SPAN = GRASP_WIDTH  # legacy width name
PICKUP_ROTATION = np.diag([1.0, -1.0, -1.0])
INSERT_ROTATION = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
_X = INSERT_ROTATION
_Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
SILVER = (0.73, 0.76, 0.80)
RED = (0.58, 0.018, 0.024)
GRAPHITE = (0.07, 0.085, 0.105)
BLACK = (0.009, 0.010, 0.012)


def sample_poses(rng: np.random.Generator, bounds):
    """The uniform index is private reset state. Keep all three seats visible."""

    def offset(key, n):
        return rng.uniform(-bounds[key], bounds[key], n) * 0.001

    def yaw(key):
        angle = np.deg2rad(rng.uniform(-bounds[key], bounds[key]))
        c, s = cos(angle), sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    origin = np.array(FAIRING_ORIGIN) + np.r_[offset("fairing_xy_mm", 2), offset("fairing_z_mm", 1)]
    pickup = np.array(STUD_ORIGIN) + np.r_[offset("stud_xy_mm", 2), 0.0]
    return {
        "true_slot": int(rng.integers(len(SLOT_OFFSETS_Z))),
        "origin": origin,
        "rotation": yaw("fairing_yaw_deg"),
        "stud_position": pickup,
        "stud_rotation": yaw("stud_yaw_deg") @ PICKUP_ROTATION,
    }


def _check_slot(true_slot):
    if (
        isinstance(true_slot, bool)
        or not isinstance(true_slot, (int, np.integer))
        or true_slot not in (0, 1, 2)
    ):
        raise ValueError("true_slot must be 0, 1 or 2")


def _triangles(mesh):
    if not mesh.is_volume:
        raise ValueError("F1 needs a watertight, consistently outward wound surface")
    return np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32)


@lru_cache(maxsize=6)
def _load(name):
    mesh = trimesh.load_mesh(MESH_DIR / f"f1_{name}.obj")
    _triangles(mesh)
    return mesh


def make_fairing_wall_mesh():
    return _load("fairing_wall")


def make_hex_boss_mesh():
    return _load("hex_boss")


def make_dummy_boss_mesh():
    return _load("dummy_boss")


def make_brake_line_mesh():
    return _load("brake_line")


def make_fastener_stud_mesh():
    return _load("fastener_stud")


def make_parts_tray_mesh():
    return _load("parts_tray")


def _visual(body, mesh, color, ir_albedo):
    vertices, faces = _triangles(mesh)
    return {
        "body": body,
        "kind": "mesh",
        "vertices": vertices,
        "faces": faces,
        "color": color,
        "ir_albedo": ir_albedo,
    }


def _wall_visuals(body, wall):
    """Preserve the dark casting, inlet and identical seats in non-USD RGB-D."""
    vertices, faces = _triangles(wall)
    x, y, z = wall.triangles_center.T
    seat = np.zeros(len(faces), dtype=bool)
    for height in SLOT_OFFSETS_Z:
        seat |= (np.hypot(y - SLOT_Y, z - height) < 0.0115) & (x > 0.00001)
    black = seat | ((x > 0.0015) & (x < 0.005) & (y > -0.078) & (y < -0.003))
    cast = (x >= WALL_THICKNESS - 1e-6) & ~black
    results = []
    for mask, color, albedo in [(~(black | cast), RED, 0.29), (cast, GRAPHITE, 0.23), (black, BLACK, 0.07)]:
        indices, local = np.unique(faces[mask].ravel(), return_inverse=True)
        results.append(
            {
                "body": body,
                "kind": "mesh",
                "vertices": vertices[indices],
                "faces": local.reshape(-1, 3).astype(np.int32),
                "color": color,
                "ir_albedo": albedo,
            }
        )
    return results


def _transform(p, rot=None):
    q = wp.quat_identity() if rot is None else wp.quat_from_matrix(wp.mat33(*np.asarray(rot).ravel()))
    return wp.transform(wp.vec3(*p), q)


def _contact(mu):
    return newton.ModelBuilder.ShapeConfig(
        density=0.0,
        mu=mu,
        ke=40000.0,
        kd=250.0,
        restitution=0.0,
        margin=0.0,
        gap=0.0,
        has_shape_collision=True,
        has_particle_collision=False,
    )


def _fixed(builder, origin, rotation, label):
    pose = _transform(origin, rotation)
    body = builder.add_link(xform=pose, label=label)
    joint = builder.add_joint_fixed(parent=-1, child=body, parent_xform=pose)
    builder.add_articulation([joint])
    return body


class _Shapes:
    """Primitive dimensions below follow the machine drawing in mm."""

    def __init__(self, builder, body, mu):
        self.builder, self.body, self.cfg = builder, body, _contact(mu)

    def box(self, center, size):
        hx, hy, hz = np.asarray(size) * 0.0005
        self.builder.add_shape_box(
            self.body, xform=_transform(np.asarray(center) * 0.001), hx=hx, hy=hy, hz=hz, cfg=self.cfg
        )

    def cylinder(self, center, r, h, rotation=None):
        self.builder.add_shape_cylinder(
            self.body,
            xform=_transform(np.asarray(center) * 0.001, rotation),
            radius=r * 0.001,
            half_height=h * 0.0005,
            cfg=self.cfg,
        )

    def hull(self, points):
        # Convex cells for the flats, curved strips and undercuts only. Never
        # convexify a whole socket, which would seal its entry and capture gap.
        hull = trimesh.convex.convex_hull(np.asarray(points, dtype=float) * 0.001)
        center = hull.bounds.mean(axis=0)
        vertices, faces = _triangles(hull.apply_translation(-center))
        mesh = newton.Mesh(vertices, faces.ravel(), compute_inertia=False)
        self.builder.add_shape_convex_hull(self.body, xform=_transform(center), mesh=mesh, cfg=self.cfg)


def _sleeve(shapes, z, x0, x1, r0, r1, outside, profile="round"):
    """Convex sectors along X. Chord error at the 7 mm throat is below 0.06 mm."""

    def radius(t):
        if profile == "square":
            return outside / max(abs(cos(t)), abs(sin(t)))
        if profile == "hex":
            return outside / cos(t % (pi / 3) - pi / 6)
        return outside

    n_sec = 8 if profile == "square" else 12
    angles = np.linspace(0, 2 * pi, n_sec + 1)
    for a, b in pairwise(angles):
        shapes.hull(
            [
                (x, SLOT_Y * 1000 + r * cos(t), z + r * sin(t))
                for x, inner in ((x0, r0), (x1, r1))
                for t in (a, b)
                for r in (inner, radius(t))
            ]
        )


def _socket(shapes, z, dummy):
    # The square front cells fill the 26 mm cut-outs in _shroud. Even the
    # rear hex uses annular sectors, so no hull bridges the pilot passage.
    _sleeve(shapes, z, 0, 1.36, 9.3, 8, 13, "square")
    _sleeve(shapes, z, 1.36, 6, 8, 8, 13, "square")
    _sleeve(shapes, z, 6, 10, 8, 8, 11.15)
    throat = 6.15 if dummy else BOSS_BORE_DIAMETER * 500
    base = BOSS_BASE_X * 1000
    end = base + BOSS_HEIGHT * 1000
    _sleeve(shapes, z, 10, base, throat, throat, 10.7)
    if dummy:
        stop = WRONG_STOP_X * 1000
        _sleeve(shapes, z, base, stop, throat, throat, DUMMY_RADIUS * 1000)
        shapes.cylinder(((stop + end) / 2, SLOT_Y * 1000, z), DUMMY_RADIUS * 1000, end - stop, _X)
    else:
        _sleeve(shapes, z, base, end, throat, throat, HEX_FLATS_M * 500, "hex")


def _shroud(shapes):
    def slab(x0, x1, y0, y1, z0, z1):
        shapes.box(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0))

    slab(84, 88, -85, 55, -95, 85)
    slab(6, 84, -85, 55, 78, 85)
    slab(6, 84, -85, 55, -95, -88)
    slab(6, 84, -85, -78, -88, 78)
    slab(6, 14, 52, 55, -88, 78)  # rigid fairing rim (x=14..84 mm is compliant optical rubber dust-seal!)
    slab(40, 84, 52, 55, -88, -72)
    slab(40, 84, 52, 55, 74, 78)
    slab(0, 6, -85, 7, -95, 85)
    slab(0, 6, 33, 55, -95, 85)
    for low, high in [(-95, -45), (-19, -13), (13, 19), (45, 85)]:
        slab(0, 6, 7, 33, low, high)


def _light_seals(builder, body):
    """Optical surfaces only. Exclude from rigid, particle and tactile contacts."""
    cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0, has_shape_collision=False, has_particle_collision=False
    )
    center = (0.062, 0.05465, 0.001)
    size = (0.0446, 0.0007, 0.1466)
    builder.add_shape_box(
        body, xform=_transform(center), hx=size[0] / 2, hy=size[1] / 2, hz=size[2] / 2, cfg=cfg, color=BLACK
    )
    parts = [trimesh.creation.box(extents=size).apply_translation(center)]
    for z in SLOT_OFFSETS_Z:
        center = (0.00987, SLOT_Y, z)
        builder.add_shape_cylinder(
            body, xform=_transform(center, _X), radius=0.0081, half_height=0.00009, cfg=cfg, color=BLACK
        )
        disk = trimesh.creation.cylinder(radius=0.0081, height=0.00018, sections=96)
        parts.append(
            disk.apply_transform(
                trimesh.transformations.rotation_matrix(pi / 2, [0, 1, 0])
            ).apply_translation(center)
        )
    return trimesh.util.concatenate(parts)


def _stand(shapes, dz):
    # The belly is fixed at -95 mm. Move only the plate, lower ends and screws.
    parts = []

    def block(center, size):
        shapes.box(center, size)
        mesh = trimesh.creation.box(extents=np.asarray(size) * 0.001)
        parts.append(mesh.apply_translation(np.asarray(center) * 0.001))

    block((50, -12.5, -154 - dz), (124, 199, 12))
    for y in (-61, 31):
        block((44, y, -121.5 - dz / 2), (64, 20, 53 + dz))
    for ys, xs, r, d in [((-100, 75), (0, 100), 5, 3.5), ((-61, 31), (1, 87), 4, 3)]:
        for y in ys:
            for x in xs:
                center = (x, y, -148 - dz + d / 2)
                shapes.cylinder(center, r, d)
                screw = trimesh.creation.cylinder(radius=r * 0.001, height=d * 0.001)
                parts.append(screw.apply_translation(np.asarray(center) * 0.001))
    return trimesh.util.concatenate(parts)


def configure_assembly_usd(root, true_slot, dz_m=0.0):
    """Set the private variant on a referenced /Asset before posing the fixture."""
    from pxr import Gf, UsdGeom

    _check_slot(true_slot)
    variants = root.GetVariantSets().GetVariantSet("true_slot")
    if str(true_slot) not in variants.GetVariantNames():
        raise ValueError("Missing F1 true_slot variant")
    variants.SetVariantSelection(str(true_slot))
    for prim in root.GetChildren():
        name = prim.GetName()
        if not name.startswith(("Bench_", "SocketCap", "Riser")):
            continue
        op = UsdGeom.Xformable(prim).MakeMatrixXform()
        m = Gf.Matrix4d(1)
        if name.startswith("Riser"):
            m.SetScale(Gf.Vec3d(1, 1, 1 + dz_m / 0.053))
            m.SetTranslateOnly(Gf.Vec3d(0, 0, 0.095 * dz_m / 0.053))
        else:
            m.SetTranslate(Gf.Vec3d(0, 0, -dz_m))
        op.Set(m)


def add_fairing_fixture(
    builder: newton.ModelBuilder, origin=FAIRING_ORIGIN, rotation=None, true_slot=0, table_z=TABLE_Z
):
    """One fixed casting with one open nut, two blind cups and a grounded stand."""
    _check_slot(true_slot)
    body = _fixed(builder, origin, rotation, "f1_fairing_shroud")
    shapes = _Shapes(builder, body, 0.52)
    _shroud(shapes)
    stand = _stand(shapes, (origin[2] - table_z - 0.160) * 1000)
    wall = make_fairing_wall_mesh()
    seals = _light_seals(builder, body)
    visuals = [
        *_wall_visuals(body, wall),
        _visual(body, stand, GRAPHITE, 0.23),
        _visual(body, seals, BLACK, 0.05),
    ]
    parts = [wall, stand]
    for i, z in enumerate(SLOT_OFFSETS_Z):
        dummy = i != true_slot
        _socket(shapes, z * 1000, dummy)
        boss = (make_dummy_boss_mesh() if dummy else make_hex_boss_mesh()).copy()
        boss.apply_translation((BOSS_BASE_X, SLOT_Y, z))
        if dummy:
            sleeve = trimesh.creation.annulus(r_min=0.00615, r_max=0.007, height=0.0015, sections=96)
            sleeve.apply_transform(trimesh.transformations.rotation_matrix(pi / 2, [0, 1, 0]))
            sleeve.apply_translation((0.01075, SLOT_Y, z))
            boss = trimesh.util.concatenate([boss, sleeve])
        parts.append(boss)
        visuals.append(_visual(body, boss, SILVER, 0.67))
    return body, _triangles(trimesh.util.concatenate(parts)), visuals


def add_brake_line(builder: newton.ModelBuilder, origin=FAIRING_ORIGIN, rotation=None):
    """A separately contactable fixed body, including crimp collars and banjos."""
    rotation = np.eye(3) if rotation is None else np.asarray(rotation)
    body = _fixed(builder, np.asarray(origin) + rotation @ BRAKE_OFFSET, rotation, "f1_brake_line")
    shapes = _Shapes(builder, body, 0.48)
    for start, end in BRAKE_SEGMENTS:
        a, b = (np.asarray((start, end)) - BRAKE_OFFSET) * 1000
        axis = int(np.argmax(b - a))
        rot = _Y if axis == 1 else None
        shapes.cylinder((a + b) / 2, BRAKE_RADIUS * 1000, b[axis] - a[axis], rot)
        ends = [(a, 1), (b, -1)]
        if axis == 1:
            ends.extend([(np.zeros(3), -1), (np.zeros(3), 1)])
        for point, direction in ends:
            center = point.copy()
            center[axis] += direction * 11.5
            shapes.cylinder(center, 5.25, 9, rot)
    # The two curved shoulders between the lower banjo and the vertical crimp.
    for sign in (-1, 1):
        for t1, t2 in pairwise(np.linspace(0, pi / 2, 5)):
            shapes.hull(
                [
                    (4 * cos(a), sign * (10 - 6 * sin(t)) * sin(a), 10 - 6 * cos(t))
                    for t in (t1, t2)
                    for a in np.linspace(0, pi, 13)
                ]
            )
    for y, z in [(-49, 0), (0, 0), (61, 0), (0, 117)]:
        for start, end, radius in [(-28, -5.2, 6.25), (-5.2, 4.9, 7), (4.9, 5.65, 6.1)]:
            shapes.cylinder(((start + end) / 2, y, z), radius, end - start, _X)
        shapes.hull(
            [(x, y + 5.45 * cos(t), z + 5.45 * sin(t)) for x in (5.65, 8.75) for t in np.arange(6) * pi / 3]
        )
    mesh = make_brake_line_mesh()
    return body, _triangles(mesh), [_visual(body, mesh, SILVER, 0.36)]


def add_fastener_stud(builder: newton.ModelBuilder, position=STUD_ORIGIN, rotation=PICKUP_ROTATION):
    """Free titanium bolt. Keep thread and grip relief on the tactile surface."""
    mesh = make_fastener_stud_mesh()
    inertia = mesh.moment_inertia * 4430.0
    body = builder.add_body(
        xform=_transform(position, rotation),
        mass=mesh.volume * 4430.0,
        com=wp.vec3(*mesh.center_mass),
        inertia=wp.mat33(*inertia.ravel()),
        label="f1_fastener_stud",
    )
    shapes = _Shapes(builder, body, 0.59)
    r = 1000 * GRASP_WIDTH / sqrt(3)
    shapes.hull([(r * cos(t), r * sin(t), z * 1000) for z in BOLT_HEAD_Z for t in np.arange(6) * pi / 3])
    shapes.cylinder((0, 0, 18.5), BOLT_FLANGE_RADIUS * 1000, 3)
    shapes.cylinder((0, 0, 32), STUD_GUIDE_RADIUS * 1000, STUD_SHAFT_LENGTH * 1000)
    return body, _triangles(mesh), [_visual(body, mesh, SILVER, 0.71)]


def add_parts_tray(builder: newton.ModelBuilder, origin=TRAY_ORIGIN, rotation=None):
    """The flange rests on the 33 mm keeper. The pilot clears the deck by 3 mm."""
    body = _fixed(builder, origin, rotation, "f1_parts_tray")
    shapes = _Shapes(builder, body, 0.58)
    shapes.box((0, 0, 3), (106, 140, 6))
    for s in (-1, 1):
        shapes.box((0, 68 * s, 9), (106, 4, 6))
        shapes.box((51 * s, 0, 9), (4, 131.8, 6))
    angles = np.linspace(0, 2 * pi, 13)
    for a, b in pairwise(angles):
        shapes.hull([(r * cos(t), r * sin(t), z) for t in (a, b) for r in (8, 18) for z in (6, 33)])
    mesh = make_parts_tray_mesh()
    return body, _triangles(mesh), [_visual(body, mesh, GRAPHITE, 0.25)]


# Keep the on-disk and body identifiers stable for existing asset consumers.
make_bolt_mesh = make_fastener_stud_mesh
add_fastener_bolt = add_fastener_stud
add_bolt = add_fastener_stud
