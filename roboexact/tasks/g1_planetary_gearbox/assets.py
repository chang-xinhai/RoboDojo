"""G1 in metres and radians. Local +Z is the insertion axis (approach from +Z).

The drum floor is z=0. Both gears include the 2 mm thrust offset. Use
origin + R_drum @ PIN_CENTER with R_drum = Rz(yaw) Rx(tilt + q_trunnion).
At zero grip rotation the loose planet presents teeth along +/-Y. The
installed idlers present teeth along +/-X. The sun follows the drum.
"""

from __future__ import annotations

import itertools
from functools import lru_cache
from math import cos, pi, radians, sin, tan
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
PIN_CENTER = np.array([0.0, -R_ORBIT, 0.0])
IDLER_CENTERS = ((-R_ORBIT, 0, 0), (R_ORBIT, 0, 0))
PLANET_TOOTH_PHASE = pi / Z_PLANET
STEM_HALF = (0.012, 0.017, 0.026)
PAD_Z = 0.048
BRACE_CENTER = np.array([0, 0.135, 0.044])
DOCK_SEAT_Z = 0.012
TRUNNION_TRAVEL = radians(25)

# Inertias about each link COM, expressed in its local axes. Effective
# masses for the hollow drum include both 85 g idlers, a 139.8 g brass
# lug and the 86.2 g arm and grip. The offset grip and lug couple Y and Z.
DRUM_MASS = 0.85
DRUM_COM = (0.0, 0.004, -0.003)
DRUM_INERTIA = (2.519678e-3, 0, 0, 0, 1.567876e-3, -2.301216e-4, 0, -2.301216e-4, 3.514943e-3)
SUN_MASS = 0.05
SUN_COM = (0.0, 0.0, 0.009)
SUN_INERTIA = (5.631406e-6, 0, 0, 0, 5.631406e-6, 0, 0, 0, 9.648355e-6)

# Integrated over the exported planet, split at the z=16 mm shoulder.
# Steel (7850 kg/m^3) below, aluminium (2700 kg/m^3) above. The +X keyway
# introduces the small negative COM offset and the nonzero product of inertia.
PLANET_MASS = 0.2429577
PLANET_COM = (-1.22344e-6, 0.0, 0.02254801)
PLANET_INERTIA = (1.199803e-4, 0, 8.30858e-9, 0, 1.152562e-4, 0, 8.30858e-9, 0, 5.601773e-5)


def _rx(a):
    return np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])


def _rz(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def sample_placement(seed: int, bounds: dict):
    """Return housing rotation, local sun phase and docked planet phase for one YAML level.

    The initial error is relative to the ring after transporting the planet
    without local spin. Both preinstalled planets stay keyed to the drum.
    """
    rng = np.random.default_rng(seed)
    yaw = radians(rng.uniform(-1, 1) * bounds["housing_yaw_deg"])
    sun = radians(rng.uniform(-1, 1) * bounds["theta_sun_deg"])
    phase = radians(rng.uniform(*bounds["planet_error_deg"])) * rng.choice([-1, 1])
    return _rz(yaw) @ _rx(radians(bounds["tilt_deg"])), sun, phase


def mesh_phase_error(theta_planet: float, theta_sun: float) -> float:
    """Largest absolute pitch-line mismatch, expressed as a planet angle.

    Moving the station by -90 degrees shifts the sun and ring by -2 and
    -7 whole pitches. The 10T wheel shifts by -2.5 pitches, so its CAD
    already includes the half pitch. theta_planet measures grip rotation
    from the seated drum frame. Compare against BACKLASH / (2 * R_PLANET).
    """
    period = 2 * pi / Z_PLANET
    return max(
        abs((a + period / 2) % period - period / 2)
        for a in (theta_planet, theta_planet + theta_sun * Z_SUN / Z_PLANET)
    )


@lru_cache(maxsize=4)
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


def make_trunnion_cradle_mesh():
    return _obj("trunnion_cradle")[0]


def make_gearbox_drum_mesh():
    return _obj("gearbox_drum")[0]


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

    q = wp.quat_identity() if rot is None else wp.quat_from_matrix(wp.mat33(*np.asarray(rot).ravel()))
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


def _asset(body, name, mesh, color, albedo):
    if not mesh.is_volume:
        raise ValueError("G1 requires closed, outward-wound surfaces")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    visual = {
        "body": body,
        "kind": "mesh",
        "usd_path": str(ASSETS / "usd" / f"g1_{name}.usd"),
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
def tooth_hulls(count: int, detailed_ring: bool = True):
    """One convex external tooth, or a set of convex internal sections.

    These are the exact lower, shoulder and 45 degree lead-in loops from
    the CAD loft. Internal flanks are concave. Taking their convex hull
    across the whole depth would close the backlash. The assembly uses
    six chords. A single inscribed pitch tangent is optional for previews.
    """
    asset, part = {
        Z_SUN: ("sun_gear", "Sun8"),
        Z_PLANET: ("planet_gear", "Planet10"),
        Z_RING: ("gearbox_drum", "InternalRing28"),
    }[count]
    mesh, groups = _obj(asset)
    # Each CAD pitch contains 17 samples per flank, 3 land and 7 root arc
    # samples. All three serialized profiles start half a pitch off +X.
    loops = np.asarray(mesh.vertices[groups[part]])[: 3 * count * 44].reshape(3, count, 44, 3)
    tooth = loops[:, 0, :37] @ _rz(pi / count)
    if not np.allclose(tooth[:, :, 2], np.array([Z_BOTTOM, Z_TOP - CHAMFER, Z_TOP])[:, None]):
        raise ValueError("G1 tooth loft has changed")
    if count != Z_RING:
        # Keep the exact contact samples at indices 2 (sun) and 10 (planet).
        flank = np.array([0, 1, 2, 3, 5, 7, 10, 13, 16])
        return (tooth[:, np.r_[flank, 18, 36 - flank[::-1]]].reshape(-1, 3),)
    if detailed_ring:
        # Split at the working contact (7), then at both samples flanking
        # the adjacent 10T base circle (13 and 14) to preserve backlash.
        cuts = (0, 5, 7, 11, 13, 14, 18)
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


def _teeth(builder, body, count, cfg, center=(0, 0, 0), *, phase=None):
    if phase is None:
        phase = pi / count
    hulls = [_hull(p) for p in tooth_hulls(count)]
    for i in range(count):
        angle = phase + i * 2 * pi / count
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
    _teeth(builder, body, Z_PLANET, cfg, phase=PLANET_TOOTH_PHASE)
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
    return _asset(body, "planet_gear", make_planet_gear_mesh(), (0.65, 0.74, 0.85), 0.72)


def _add_cradle(builder, body, cfg):
    """Stationary shapes in the yaw-only axle frame."""
    _box(builder, body, cfg, (0, 0, -0.099), (0.104, 0.067, 0.006))
    _box(builder, body, cfg, (0, 0, -0.091), (0.101, 0.064, 0.002))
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
        builder.add_shape_convex_hull(body, mesh=cheek, cfg=cfg, xform=_transform((sign * 0.086, 0, 0)))
        axis = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        builder.add_shape_cylinder(
            body, radius=0.015, half_height=0.002, cfg=cfg, xform=_transform((sign * 0.097, 0, 0), axis)
        )


def _add_drum(builder, body):
    """Moving contact geometry, including fixed idlers and the brace."""
    cfg = _contact(0.28)
    case = _contact(0.55)
    # Match the relieved underside through the full 45 degree sweep.
    _cylinder(builder, body, case, 0.073, -0.022, -0.016)
    _cylinder(builder, body, case, R_OUTER, -0.016, 0)
    _wall(builder, body, case, R_RING + 1.25 * M_MOD, R_OUTER, 0, Z_TOP, Z_RING)
    _wall(builder, body, case, 0.069, R_OUTER, Z_TOP, Z_RIM, 48)
    for i in range(8):
        angle = (i + 0.5) * pi / 4
        _cylinder(builder, body, case, 0.005, Z_TOP, Z_RIM, 0.071 * cos(angle), 0.071 * sin(angle))
    _teeth(builder, body, Z_RING, cfg)
    for center in IDLER_CENTERS:
        _teeth(builder, body, Z_PLANET, cfg, center, phase=0.0)
        _cylinder(builder, body, cfg, R_PLANET - 1.25 * M_MOD, Z_BOTTOM, Z_TOP, *center[:2])
    for x, y, _ in (*IDLER_CENTERS, PIN_CENTER, (0, 0, 0)):
        _cylinder(builder, body, cfg, 0.0117, 0, Z_BOTTOM, x, y)
    # A turned 45 degree nose leaves the full 10 mm alignment diameter
    # along the shank. It starts entering only after the teeth clear.
    a = np.arange(48) * 2 * pi / 48
    unit = np.column_stack((np.cos(a), np.sin(a)))
    nose = _hull(
        np.vstack(
            (_layer(unit * PIN_RADIUS, PIN_HEIGHT - 0.0005), _layer(unit * (PIN_RADIUS - 0.0005), PIN_HEIGHT))
        )
    )
    _cylinder(builder, body, cfg, PIN_RADIUS, 0, PIN_HEIGHT - 0.0005, *PIN_CENTER[:2])
    builder.add_shape_convex_hull(body, mesh=nose, xform=_transform(PIN_CENTER), cfg=cfg)
    _box(builder, body, case, (0, 0.094, -0.028), (0.0155, 0.051, 0.006))
    for r, lo, hi in [(0.016, -0.022, -0.0115), (0.011, -0.0115, 0.011), (0.016, 0.011, 0.073)]:
        _cylinder(builder, body, case, r, lo, hi, y=BRACE_CENTER[1])
    _box(builder, body, case, (0, -0.044, -0.029), (0.028, 0.011, 0.007))


def add_gearbox_assembly(
    builder: newton.ModelBuilder, origin, yaw_rad: float, tilt_rad: float, theta_sun: float, table_z: float
):
    """Build one fixed/revolute/fixed articulation. q=0 is the nominal lower stop.

    Return cradle, drum and sun body IDs, the revolute joint ID, drum and
    sun tactile arrays, and the three body-local visual bindings.
    """
    import warp as wp

    if abs(origin[2] - table_z - 0.105) > 1e-6:
        raise ValueError("G1 axle must be 105 mm above the table")
    if abs(theta_sun) * R_SUN >= BACKLASH / 2:
        raise ValueError("Sun phase would preload the captive idlers")

    yaw = _rz(yaw_rad)
    drum_rotation = yaw @ _rx(tilt_rad)
    cradle_pose = _transform(origin, yaw)
    cradle_body = builder.add_link(xform=cradle_pose)
    drum_body = builder.add_link(
        xform=_transform(origin, drum_rotation),
        mass=DRUM_MASS,
        com=wp.vec3(*DRUM_COM),
        inertia=wp.mat33(*DRUM_INERTIA),
    )
    sun_body = builder.add_link(
        xform=_transform(origin, drum_rotation @ _rz(theta_sun)),
        mass=SUN_MASS,
        com=wp.vec3(*SUN_COM),
        inertia=wp.mat33(*SUN_INERTIA),
    )
    j_cradle_fixed = builder.add_joint_fixed(parent=-1, child=cradle_body, parent_xform=cradle_pose)
    j_trunnion_revolute = builder.add_joint_revolute(
        parent=cradle_body,
        child=drum_body,
        parent_xform=_transform((0, 0, 0), _rx(tilt_rad)),
        axis=(1.0, 0.0, 0.0),
        limit_lower=0.0,
        limit_upper=TRUNNION_TRAVEL,
        # Dampen stop impacts only. Free travel has bearing drag alone.
        limit_kd=50.0,
        target_ke=0.0,
        target_kd=0.0,
        damping=0.015,
        armature=0.0005,
        collision_filter_parent=True,
    )
    j_sun_fixed = builder.add_joint_fixed(
        parent=drum_body,
        child=sun_body,
        parent_xform=_transform((0, 0, 0), _rz(theta_sun)),
        collision_filter_parent=True,
    )
    builder.add_articulation([j_cradle_fixed, j_trunnion_revolute, j_sun_fixed])

    _add_cradle(builder, cradle_body, _contact(0.55))
    _add_drum(builder, drum_body)
    steel = _contact(0.28)
    _cylinder(builder, sun_body, steel, R_SUN - 1.25 * M_MOD, Z_BOTTOM, Z_TOP)
    _teeth(builder, sun_body, Z_SUN, steel)

    _, _, visuals = _asset(
        cradle_body, "trunnion_cradle", make_trunnion_cradle_mesh(), (0.10, 0.14, 0.19), 0.33
    )
    _, drum_mesh, drum_visuals = _asset(
        drum_body, "gearbox_drum", make_gearbox_drum_mesh(), (0.14, 0.18, 0.23), 0.33
    )
    _, sun_mesh, sun_visuals = _asset(sun_body, "sun_gear", make_sun_gear_mesh(), (0.98, 0.49, 0.076), 0.66)
    visuals.extend(drum_visuals)
    visuals.extend(sun_visuals)
    return cradle_body, drum_body, sun_body, j_trunnion_revolute, drum_mesh, sun_mesh, visuals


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
    return _asset(body, "gear_dock", make_gear_dock_mesh(), (0.10, 0.16, 0.24), 0.35)
