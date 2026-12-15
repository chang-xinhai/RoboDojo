"""G1 in metres and radians. Local +Z is the insertion axis (approach from +Z).

The housing floor is z=0. Both gear files include the 2 mm thrust offset.
For a seated planet use position = origin + rotation @ PIN_CENTER. At zero
phase a planet tooth points along +X, and both the sun and ring present gaps.
Use the *same* floor rotation for the sun, then apply theta_sun about local Z.
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from math import atan2, cos, pi, radians, sin, tan
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh

if TYPE_CHECKING:
    import newton

ASSETS = Path(__file__).resolve().parents[3] / "assets"
M_MOD = 0.0045
PRESSURE_ANGLE = radians(20)
BACKLASH = 0.00090
Z_SUN = 8
Z_PLANET = 10
Z_RING = 28
R_SUN = M_MOD * Z_SUN / 2
R_PLANET = M_MOD * Z_PLANET / 2
R_RING = M_MOD * Z_RING / 2
R_ORBIT = 0.0405
FACE_WIDTH = 0.014
Z_BOTTOM, Z_TOP, Z_RIM = 0.002, 0.016, 0.018
CHAMFER = 0.0006
R_OUTER = 0.076
PIN_RADIUS, PIN_HEIGHT = 0.005, 0.012
BORE_RADIUS = 0.0052
PIN_CENTER = np.array([R_ORBIT, 0, 0])
STEM_HALF = (0.012, 0.017, 0.026)
PAD_Z = 0.048
BRACE_CENTER = np.array([0, 0.135, 0.044])
DOCK_SEAT_Z = 0.012
NOMINAL_TILT = radians(12)

# Integrated over the exported planet, split at the z=16 mm shoulder.
# Steel (7850 kg/m^3) below, aluminium (2700 kg/m^3) above. The +X keyway
# introduces the small negative COM offset and the nonzero product of inertia.
PLANET_MASS = 0.2430328
PLANET_COM = (-1.22306e-6, 0.0, 0.02254382)
PLANET_INERTIA = (1.200101e-4, 0, 8.30981e-9, 0, 1.152860e-4, 0, 8.30981e-9, 0, 5.604723e-5)


def _rx(a):
    return np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])


def _rz(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def sample_placement(seed: int, bounds: dict):
    """Return housing rotation, local sun phase and docked planet phase for one YAML level.

    The initial error is relative to the ring after transporting the planet
    without local spin. The preinstalled planet stays at the zero datum.
    """
    rng = np.random.default_rng(seed)
    yaw = radians(rng.uniform(-1, 1) * bounds["housing_yaw_deg"])
    sun = radians(rng.uniform(-1, 1) * bounds["theta_sun_deg"])
    phase = radians(rng.uniform(*bounds["planet_error_deg"])) * rng.choice([-1, 1])
    return _rz(yaw) @ _rx(radians(bounds["tilt_deg"])), sun, phase


def mesh_phase_error(theta_planet: float, theta_sun: float) -> float:
    """Largest absolute pitch-line mismatch, expressed as a planet angle.

    Compare both meshes against BACKLASH/(2*R_PLANET). This kinematic
    diagnostic does not replace the axial seat or virtual torque tests.
    """
    period = 2 * pi / Z_PLANET
    return max(
        abs((a + period / 2) % period - period / 2)
        for a in (theta_planet, theta_planet + theta_sun * Z_SUN / Z_PLANET)
    )


@lru_cache(maxsize=3)
def _obj(name):
    """Read the named sections written by cad_g1_blender, retaining loft order."""
    raw = (ASSETS / "meshes" / f"g1_{name}.obj").read_text(encoding="ascii")
    verts, faces, groups = [], [], {}
    start = 0
    for section in raw.split("\ng ")[1:]:
        part, data = section.split("\n", 1)
        points, triangles = data.split("\nf ", 1)
        v = np.fromstring(points.replace("v ", ""), sep=" ").reshape(-1, 3)
        f = np.fromstring(triangles.replace("f ", ""), dtype=np.int32, sep=" ").reshape(-1, 3) - 1
        groups[part] = slice(start, start + len(v))
        start += len(v)
        verts.append(v)
        faces.append(f)
    mesh = trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)
    if not mesh.is_volume:
        raise ValueError(f"Invalid G1 mesh {name}")
    return mesh, groups


def make_sun_gear_mesh():
    return _obj("sun_gear")[0]


def make_planet_gear_mesh():
    return _obj("planet_gear")[0]


@lru_cache(maxsize=4)
def make_gearbox_housing_mesh(tilt: float = NOMINAL_TILT):
    """Keep the trunnion base on the bench. For USD set /Asset/Cradle rotateXYZ.x to -tilt in degrees."""
    original, groups = _obj("gearbox_housing")
    mesh = original.copy()
    unroll = _rx(NOMINAL_TILT - tilt)
    for group, ids in groups.items():
        if group.startswith("Cradle_"):
            mesh.vertices[ids] = np.einsum("ij,nj->ni", unroll, original.vertices[ids])
    return mesh


@lru_cache(maxsize=1)
def make_gear_dock_mesh():
    """The dock has only a USD deliverable. Its mesh is triangulated on export."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(ASSETS / "usd" / "g1_gear_dock.usd"))
    cache = UsdGeom.XformCache()
    parts = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        geom = UsdGeom.Mesh(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        vertices = np.array([matrix.Transform(p) for p in geom.GetPointsAttr().Get()])
        faces = np.asarray(geom.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        parts.append(trimesh.Trimesh(vertices, faces, process=False))
    return trimesh.util.concatenate(parts)


def _transform(p, rot=None):
    import warp as wp

    from ...robot.kinematics import matrix_to_quat_xyzw

    q = wp.quat_identity() if rot is None else wp.quat(*matrix_to_quat_xyzw(rot))
    return wp.transform(wp.vec3(*p), q)


def _contact(mu):
    import newton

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


def _fixed(builder, position, rotation):
    pose = _transform(position, rotation)
    body = builder.add_link(xform=pose)
    joint = builder.add_joint_fixed(parent=-1, child=body, parent_xform=pose)
    builder.add_articulation([joint])
    return body


def _asset(body, mesh, color, albedo):
    if not mesh.is_volume:
        raise ValueError("G1 requires closed, outward-wound surfaces")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    visual = {
        "body": body,
        "kind": "mesh",
        "vertices": vertices,
        "faces": faces,
        "color": color,
        "ir_albedo": albedo,
    }
    return body, (vertices, faces), [visual]


def _hull(points):
    """Give Newton explicit outward-wound triangles, with no automatic mass contributions."""
    import newton

    hull = trimesh.convex.convex_hull(points)
    return newton.Mesh(
        np.asarray(hull.vertices, dtype=np.float32),
        np.asarray(hull.faces, dtype=np.int32).ravel(),
        compute_inertia=False,
        maxhullvert=len(hull.vertices),
    )


def _layer(xy, z):
    return np.column_stack((xy, np.full(len(xy), z)))


@lru_cache(maxsize=4)
def tooth_hulls(count: int, detailed_ring: bool = False):
    """One convex external tooth, or a pitch-tangent internal trapezoid.

    These are the exact lower, shoulder and 45 degree lead-in loops from
    the CAD loft. Internal flanks are concave. Taking their convex hull
    across the whole depth would close the backlash. Use one inscribed
    pitch tangent for speed, or five short chords for sub-0.1 mm fidelity.
    """
    asset, part = {
        Z_SUN: ("sun_gear", "Sun8"),
        Z_PLANET: ("planet_gear", "Planet10"),
        Z_RING: ("gearbox_housing", "InternalRing28"),
    }[count]
    mesh, groups = _obj(asset)
    # Each CAD pitch contains 17 samples per flank, 3 land and 7 root arc
    # samples. The first ring and sun teeth are half a pitch off +X.
    loops = np.asarray(mesh.vertices[groups[part]])[: 3 * count * 44].reshape(3, count, 44, 3)
    tooth = loops[:, 0, :37] @ _rz(0 if count == Z_PLANET else pi / count)
    if not np.allclose(tooth[:, :, 2], np.array([Z_BOTTOM, Z_TOP - CHAMFER, Z_TOP])[:, None]):
        raise ValueError("G1 tooth loft has changed")
    if count != Z_RING:
        # Retain the pitch circle, base, root and tip. The 51-vertex hull
        # stays within 0.04 mm of the full flank at each loft section.
        flank = np.array([0, 1, 3, 5, 7, 10, 13, 16])
        return (tooth[:, np.r_[flank, 18, 36 - flank[::-1]]].reshape(-1, 3),)
    if detailed_ring:
        cuts = (0, 4, 8, 12, 14, 18)
        return tuple(
            np.concatenate((tooth[:, i : j + 1], tooth[:, 36 - j : 37 - i]), axis=1).reshape(-1, 3)
            for i, j in itertools.pairwise(cuts)
        )
    half = pi / (2 * count) - BACKLASH / (4 * R_RING)
    slope = tan(PRESSURE_ANGLE + half)

    def trapezoid(d, z):
        x0, x1 = R_RING - M_MOD + d, R_RING + 1.25 * M_MOD
        x = np.array([x0, x1, x1, x0])
        width = R_RING * sin(half) + (x - R_RING * cos(half)) * slope - d / cos(PRESSURE_ANGLE + half)
        return _layer(np.column_stack((x, width * [-1, -1, 1, 1])), z)

    return (np.vstack((trapezoid(0, Z_BOTTOM), trapezoid(0, Z_TOP - CHAMFER), trapezoid(CHAMFER, Z_TOP))),)


def _teeth(builder, body, count, cfg, center=(0, 0, 0), detailed_ring=False):
    hulls = [_hull(p) for p in tooth_hulls(count, detailed_ring)]
    for i in range(count):
        angle = (i + (0 if count == Z_PLANET else 0.5)) * 2 * pi / count
        for hull in hulls:
            builder.add_shape_convex_hull(body, mesh=hull, xform=_transform(center, _rz(angle)), cfg=cfg)


def _cylinder(builder, body, cfg, radius, lo, hi, x=0.0, y=0.0):
    builder.add_shape_cylinder(
        body, radius=radius, half_height=(hi - lo) / 2, xform=_transform((x, y, (lo + hi) / 2)), cfg=cfg
    )


def _box(builder, body, cfg, center, half, rotation=None):
    builder.add_shape_box(
        body, xform=_transform(center, rotation), hx=half[0], hy=half[1], hz=half[2], cfg=cfg
    )


def _wall(builder, body, cfg, inner, outer, lo, hi, count):
    # Convex sectors stay within the outer diameter. Inner flats are
    # tangent to the aperture so they cannot block an incoming gear.
    a = pi / count
    theta = np.linspace(-a, a, 5)
    arc = outer * np.column_stack((np.cos(theta), np.sin(theta)))
    xy = np.vstack((arc, [inner, inner * tan(a)], [inner, -inner * tan(a)]))
    sector = _hull(np.vstack((_layer(xy, lo), _layer(xy, hi))))
    for i in range(count):
        builder.add_shape_convex_hull(body, mesh=sector, xform=_transform((0, 0, 0), _rz(2 * a * i)), cfg=cfg)


def _bored_hub(builder, body, cfg):
    # A solid hub cylinder would plug the precision bore. Convex annular
    # sectors circumscribe it, including the 0.55 mm entrance chamfer.
    count = 24
    a = pi / count
    root = R_PLANET - 1.25 * M_MOD
    outer = [(root * cos(t), root * sin(t)) for t in (-a, 0, a)]

    def section(r, z):
        return _layer([*outer, (r, r * tan(a)), (r, -r * tan(a))], z)

    sector = _hull(
        np.vstack(
            (
                section(BORE_RADIUS + 0.00055, Z_BOTTOM),
                section(BORE_RADIUS, Z_BOTTOM + 0.00055),
                section(BORE_RADIUS, Z_TOP),
            )
        )
    )
    for i in range(count):
        builder.add_shape_convex_hull(body, mesh=sector, xform=_transform((0, 0, 0), _rz(2 * a * i)), cfg=cfg)


def add_planet_gear(builder: newton.ModelBuilder, position, rotation):
    """Right arm workpiece. Pass the dock datum + 10 mm along world Z for pickup."""
    import warp as wp

    body = builder.add_body(
        xform=_transform(position, rotation),
        mass=PLANET_MASS,
        com=wp.vec3(*PLANET_COM),
        inertia=wp.mat33(*PLANET_INERTIA),
    )
    cfg = _contact(0.28)
    _bored_hub(builder, body, cfg)
    _teeth(builder, body, Z_PLANET, cfg)
    # Keep the through bore open above the end of the pin too. The flat
    # proxies back the grooved surfaces where FlashTac owns gel contact.
    _wall(builder, body, cfg, BORE_RADIUS, 0.0146, Z_TOP, 0.0215, 12)
    hx, hy, _ = STEM_HALF
    stem = _contact(0.55)
    for side in (-1, 1):
        _box(
            builder,
            body,
            stem,
            (0, side * (hy + BORE_RADIUS) / 2, 0.04475),
            (hx, (hy - BORE_RADIUS) / 2, 0.02325),
        )
        _box(
            builder,
            body,
            stem,
            (side * (hx + BORE_RADIUS) / 2, 0, 0.04475),
            ((hx - BORE_RADIUS) / 2, BORE_RADIUS, 0.02325),
        )
    return _asset(body, make_planet_gear_mesh(), (0.62, 0.69, 0.76), 0.72)


def add_sun_gear(builder: newton.ModelBuilder, position, rotation, theta_sun: float = 0.0):
    """Lock the indexed sun for the insertion and virtual torque check."""
    if abs(theta_sun) * R_SUN >= BACKLASH / 2:
        raise ValueError("Sun phase would preload the captive planet")
    body = _fixed(builder, position, rotation @ _rz(theta_sun))
    cfg = _contact(0.28)
    _cylinder(builder, body, cfg, R_SUN - 1.25 * M_MOD, Z_BOTTOM, Z_TOP)
    _teeth(builder, body, Z_SUN, cfg)
    return _asset(body, make_sun_gear_mesh(), (0.48, 0.55, 0.61), 0.66)


def _add_cradle(builder, body, cfg, tilt):
    upright = _rx(-tilt)

    def support(center, half):
        _box(builder, body, cfg, upright @ center, half, upright)

    support((0, 0, -0.099), (0.104, 0.067, 0.006))
    support((0, 0, -0.091), (0.101, 0.064, 0.002))
    support((0, 0, -0.0845), (0.071, 0.030, 0.0045))
    arc = np.linspace(0, pi, 17)
    yz = np.vstack(
        (
            [[-0.047, -0.089], [0.047, -0.089], [0.047, -0.076]],
            0.017 * np.column_stack((np.cos(arc), np.sin(arc))),
            [-0.047, -0.076],
        )
    )
    cheek = _hull(np.vstack([np.column_stack((np.full(len(yz), x), yz)) for x in (-0.009, 0.009)]))
    for sign in (-1, 1):
        builder.add_shape_convex_hull(
            body, mesh=cheek, cfg=cfg, xform=_transform((sign * 0.086, 0, 0), upright)
        )
        axis = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        builder.add_shape_cylinder(
            body, radius=0.015, half_height=0.0043, cfg=cfg, xform=_transform((sign * 0.0993, 0, 0), axis)
        )


def add_gearbox_housing(
    builder: newton.ModelBuilder, origin, rotation, table_z=0.750, *, detailed_ring=False
):
    """Fixed housing and installed idler. Use Rz(yaw) @ Rx(tilt) about the floor centre."""
    tilt = atan2(rotation[2, 1], rotation[2, 2])
    if abs(origin[2] - table_z - 0.105) > 1e-6 or abs(rotation[2, 0]) > 1e-6:
        raise ValueError("G1 trunnion must be horizontal and 105 mm above the table")
    body = _fixed(builder, origin, rotation)
    cfg = _contact(0.28)
    case = _contact(0.55)
    _cylinder(builder, body, case, R_OUTER, -0.022, 0)
    _wall(builder, body, case, R_RING + 1.25 * M_MOD, R_OUTER, 0, Z_TOP, Z_RING)
    _wall(builder, body, case, 0.069, R_OUTER, Z_TOP, Z_RIM, 48)
    for i in range(6):
        angle = (i + 0.5) * pi / 3
        _cylinder(builder, body, case, 0.005, Z_TOP, Z_RIM, 0.071 * cos(angle), 0.071 * sin(angle))
    _teeth(builder, body, Z_RING, cfg, detailed_ring=detailed_ring)
    _teeth(builder, body, Z_PLANET, cfg, (-R_ORBIT, 0, 0))
    _cylinder(builder, body, cfg, R_PLANET - 1.25 * M_MOD, Z_BOTTOM, Z_TOP, -R_ORBIT)
    for x in (-R_ORBIT, 0, R_ORBIT):
        _cylinder(builder, body, cfg, 0.0117, 0, Z_BOTTOM, x)
    # A turned 45 degree nose leaves the full 10 mm alignment diameter
    # along the shank. It starts entering only after the teeth clear.
    a = np.arange(48) * 2 * pi / 48
    unit = np.column_stack((np.cos(a), np.sin(a)))
    nose = _hull(
        np.vstack(
            (_layer(unit * PIN_RADIUS, PIN_HEIGHT - 0.0005), _layer(unit * (PIN_RADIUS - 0.0005), PIN_HEIGHT))
        )
    )
    _cylinder(builder, body, cfg, PIN_RADIUS, 0, PIN_HEIGHT - 0.0005, R_ORBIT)
    builder.add_shape_convex_hull(body, mesh=nose, xform=_transform(PIN_CENTER), cfg=cfg)
    _box(builder, body, case, (0, 0.094, -0.028), (0.0155, 0.051, 0.006))
    for r, lo, hi in [(0.016, -0.022, -0.0115), (0.011, -0.0115, 0.011), (0.016, 0.011, 0.073)]:
        _cylinder(builder, body, case, r, lo, hi, y=BRACE_CENTER[1])
    _add_cradle(builder, body, case, tilt)
    return _asset(body, make_gearbox_housing_mesh(tilt), (0.12, 0.15, 0.19), 0.33)


def add_gear_dock(builder: newton.ModelBuilder, position, rotation=None):
    """Bench datum at the base. The planet rests on the 12 mm turned land."""
    body = _fixed(builder, position, rotation)
    cfg = _contact(0.45)
    _box(builder, body, cfg, (0, 0, 0.003), (0.046, 0.043, 0.003))
    _box(builder, body, cfg, (0, 0, 0.0075), (0.044, 0.041, 0.0015))
    _cylinder(builder, body, cfg, 0.036, 0.009, 0.0112)
    _cylinder(builder, body, cfg, 0.0152, 0.0112, DOCK_SEAT_Z)
    _cylinder(builder, body, cfg, 0.0049, DOCK_SEAT_Z, 0.019)
    _wall(builder, body, cfg, 0.0285, 0.036, 0.0112, 0.0148, 24)
    for x in (-0.036, 0.036):
        for y in (-0.032, 0.032):
            _cylinder(builder, body, cfg, 0.00375, 0.009, 0.0135, x, y)
    return _asset(body, make_gear_dock_mesh(), (0.10, 0.16, 0.24), 0.35)
