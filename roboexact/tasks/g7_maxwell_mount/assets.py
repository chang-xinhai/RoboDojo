"""G7 geometry in metres. Board origin is the top face, mount origin is the disc centre."""

from __future__ import annotations

from functools import lru_cache
from math import pi, sqrt

import newton
import numpy as np
import trimesh
import warp as wp
from scipy.spatial import Delaunay

from ...robot.kinematics import matrix_to_quat_xyzw, rpy_to_matrix

BOARD_SIZE = (0.180, 0.180, 0.016)
BOARD_COLOR = (0.07, 0.08, 0.09)
SILVER = (0.76, 0.78, 0.82)
R_POCKET = R_PIN = 0.032
R_BALL = 0.005
PIN_Z = -0.012
DISC_RADIUS = 0.038
DISC_HALF_HEIGHT = 0.005
STEM_HALF = (0.011, 0.018, 0.022)
STEM_CENTER_Z = DISC_HALF_HEIGHT + STEM_HALF[2]
MOUNT_MASS = 0.150
# Lightened carrier, hollow grasp stem and steel ball studs. Lump each short
# neck into its ball. A solid aluminium stem alone would weigh about 94 g.
STEM_MASS = 0.032
STUD_MASS = 0.014 / 3
COM_Z = (STEM_MASS * STEM_CENTER_Z + 3 * STUD_MASS * PIN_Z) / MOUNT_MASS
GROOVE_RISE = 0.009
# Unequal radial lengths key the three pockets visually without moving their datums.
GROOVE_HALF_LENGTHS = (0.013, 0.011, 0.009)
RADIAL = np.array([[1.0, 0.0, 0.0], [-0.5, sqrt(3) / 2, 0.0], [-0.5, -sqrt(3) / 2, 0.0]])
TANGENT = np.cross([0.0, 0.0, 1.0], RADIAL)
PIN_CENTERS = R_PIN * RADIAL + [0.0, 0.0, PIN_Z]

# In the tangential section the faces are z = +/-y. The signed distance
# (z -/+ y)/sqrt(2) must equal r on BOTH planes. Contact occurs at
# |y| = z = r/sqrt(2), inside the ramps. The ball clears the plate by 2.071 mm.
Z_SEAT_LOCAL = sqrt(2) * R_BALL
SEATED_DISC_Z = Z_SEAT_LOCAL - PIN_Z
PIN_TARGETS = R_POCKET * RADIAL + [0.0, 0.0, Z_SEAT_LOCAL]


def wall_reactions(board_rot: np.ndarray) -> np.ndarray:
    """Exact static normal loads (N), ordered by pocket and then wall (-y, +y).

    All six normals pass through ball centres. About the centre of the pin
    circle the required moment is h * ez x F. Resolving it with the three
    radial lever arms fixes the vertical loads V. Force balance and zero yaw
    moment fix transverse loads H. (V +/- H)/sqrt(2) >= 0 certifies equilibrium
    with zero friction demand, even before the Coulomb cones are included.
    """
    force = MOUNT_MASS * 9.81 * board_rot[2]
    h = COM_Z - PIN_Z
    vertical = (force[2] - 2 * h / R_PIN * (RADIAL @ force)) / 3
    transverse = 2 * (TANGENT @ force) / 3
    return np.column_stack((vertical + transverse, vertical - transverse)) / sqrt(2)


def _transform(p, rot=None) -> wp.transform:
    q = wp.quat_identity() if rot is None else wp.quat(*matrix_to_quat_xyzw(rot))
    return wp.transform(wp.vec3(*p), q)


def _contact(mu: float) -> newton.ModelBuilder.ShapeConfig:
    # Zero geometric inflation. 2/kd = 8 ms (two MJWarp substeps).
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


def _triangles(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    if not mesh.is_volume:
        raise ValueError("G7 mesh must be closed and consistently outward wound")
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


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


def _flat_face(rim, holes, *, bottom=False) -> trimesh.Trimesh:
    """Triangulate the flat metal between the rim and the separated convex sockets."""
    loops = [rim, *holes]
    points = np.vstack(loops)
    loop = np.repeat(np.arange(len(loops)), [len(v) for v in loops])
    faces = Delaunay(points[:, :2]).simplices
    # All socket edges are Delaunay edges for these radii and spacing.
    faces = faces[(loop[faces[:, 0]] == 0) | (np.ptp(loop[faces], axis=1) != 0)]
    return trimesh.Trimesh(points, faces[:, ::-1] if bottom else faces, process=False)


def _flute_recess_m(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Machined CNC grip channels + tactile optical index detent on the +/-Y gripping faces.

    Returns inward recess in meters in [0, 0.00080], strictly zero on the stem perimeter
    so the stitched manifold topology and outer 36.0 mm nominal jaw width stay exact.
    """
    hx, _, hz = STEM_HALF
    z_rel = z - STEM_CENTER_Z
    # Smooth window strictly zero at stem boundary so boundary edges stay coplanar
    wx = np.clip((hx - 0.0012 - np.abs(x)) / 0.0016, 0.0, 1.0)
    wz = np.clip((hz - 0.0040 - np.abs(z_rel)) / 0.0020, 0.0, 1.0)
    win = (wx * wx * (3.0 - 2.0 * wx)) * (wz * wz * (3.0 - 2.0 * wz))

    # Three horizontal CNC grip flutes (pitch 5.2 mm, half-width 1.05 mm, depth 0.72 mm)
    recess = np.zeros_like(x, dtype=np.float64)
    for z0 in (-0.0052, 0.0, 0.0052):
        dz = np.abs(z_rel - z0)
        g = np.clip(1.0 - dz / 0.00135, 0.0, 1.0)
        g = g * g * (3.0 - 2.0 * g)
        recess = np.maximum(recess, 0.00072 * g)

    # Asymmetric circular tactile orientation detent (radius 2.6 mm at x=+3.6 mm, z_rel=+2.6 mm)
    r_det = np.hypot(x - 0.0036, z_rel - 0.0026)
    det = np.clip(1.0 - r_det / 0.0028, 0.0, 1.0)
    det = det * det * (3.0 - 2.0 * det)
    recess = np.maximum(recess, 0.00080 * det)
    return recess * win


def _make_fluted_stem() -> trimesh.Trimesh:
    """Watertight open-bottom hollow-stitched stem with machined +/-Y CNC grip flutes."""
    hx, hy, hz = STEM_HALF
    z_bot = DISC_HALF_HEIGHT
    z_top = DISC_HALF_HEIGHT + 2.0 * hz
    nx, nz = 28, 40
    xs = np.linspace(-hx, hx, nx + 1)
    zs = np.linspace(z_bot, z_top, nz + 1)
    parts: list[trimesh.Trimesh] = []

    # +/-Y faces: subdivided grid with smooth inward CNC flutes (strictly zero at perimeter)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    recess = _flute_recess_m(X, Z)
    for sign_y in (-1.0, 1.0):
        Y = sign_y * (hy - recess)
        verts = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
        faces = []
        stride = nz + 1
        for i in range(nx):
            for j in range(nz):
                v00 = i * stride + j
                v10 = (i + 1) * stride + j
                v11 = (i + 1) * stride + (j + 1)
                v01 = i * stride + (j + 1)
                if sign_y > 0:
                    faces.append([v00, v01, v11])
                    faces.append([v00, v11, v10])
                else:
                    faces.append([v00, v11, v01])
                    faces.append([v00, v10, v11])
        parts.append(trimesh.Trimesh(verts, np.asarray(faces, dtype=np.int32), process=False))

    # +/-X side walls (matching exact Z discretization along perimeter edges)
    for sign_x in (-1.0, 1.0):
        x_val = sign_x * hx
        verts = []
        for y_val in (-hy, hy):
            for z_val in zs:
                verts.append([x_val, y_val, z_val])
        verts = np.asarray(verts, dtype=np.float64)
        faces = []
        n_z = len(zs)
        for j in range(nz):
            a0, a1 = j, j + 1
            b0, b1 = n_z + j, n_z + j + 1
            if sign_x > 0:
                faces.append([a0, b0, b1])
                faces.append([a0, b1, a1])
            else:
                faces.append([a0, b1, b0])
                faces.append([a0, a1, b1])
        parts.append(trimesh.Trimesh(verts, np.asarray(faces, dtype=np.int32), process=False))

    # Top cap (+Z, matching exact X discretization along +/-Y perimeter edges)
    verts_top = []
    for y_val in (-hy, hy):
        for x_val in xs:
            verts_top.append([x_val, y_val, z_top])
    verts_top = np.asarray(verts_top, dtype=np.float64)
    faces_top = []
    n_x = len(xs)
    for i in range(nx):
        a0, a1 = i, i + 1
        b0, b1 = n_x + i, n_x + i + 1
        faces_top.append([a0, a1, b1])
        faces_top.append([a0, b1, b0])
    parts.append(trimesh.Trimesh(verts_top, np.asarray(faces_top, dtype=np.int32), process=False))

    stem = trimesh.util.concatenate(parts)
    stem.merge_vertices()
    return stem


@lru_cache(maxsize=1)
def make_mount_mesh() -> trimesh.Trimesh:
    """One manifold surface with machined CNC grip flutes and no buried end caps."""
    half = DISC_HALF_HEIGHT
    rim = trimesh.creation.cylinder(radius=DISC_RADIUS, height=2 * half, sections=96)
    rim.update_faces(np.abs(rim.face_normals[:, 2]) < 0.5)
    rim.remove_unreferenced_vertices()
    stem = _make_fluted_stem()

    # A 5 mm diameter neck meets each sphere at latitude +60 degrees.
    # Sample the two -45 degree tangencies exactly, also in azimuth (48 % 12 = 0).
    lat = np.deg2rad(np.linspace(-90, 60, 21))
    profile = np.column_stack((R_BALL * np.cos(lat), PIN_Z + R_BALL * np.sin(lat)))
    profile = np.vstack((profile, [R_BALL / 2, -half], [0, -half]))
    pin = trimesh.creation.revolve(profile, sections=48)
    pin.update_faces(pin.face_normals[:, 2] < 0.99999)
    pin.remove_unreferenced_vertices()
    pins = [pin.copy().apply_translation(radial * R_PIN) for radial in RADIAL]

    def edge(part, z):
        return part.vertices[np.isclose(part.vertices[:, 2], z, atol=1e-10, rtol=0)]

    top = _flat_face(edge(rim, half), [edge(stem, half)])
    base = _flat_face(edge(rim, -half), [edge(p, -half) for p in pins], bottom=True)
    mesh = trimesh.util.concatenate([rim, top, base, stem, *pins])
    mesh.merge_vertices()
    if not mesh.is_volume or mesh.euler_number != 2:
        raise ValueError("Invalid Maxwell carrier topology")
    return mesh


def _mount_inertia():
    """Centroidal principal moments, including parallel-axis shifts."""
    disc_mass = MOUNT_MASS - STEM_MASS - 3 * STUD_MASS
    disc_xy = DISC_RADIUS**2 / 4 + DISC_HALF_HEIGHT**2 / 3 + COM_Z**2
    stud_xy = 0.4 * R_BALL**2 + R_PIN**2 / 2 + (PIN_Z - COM_Z) ** 2
    moments = disc_mass * np.array([disc_xy, disc_xy, DISC_RADIUS**2 / 2])
    moments += 3 * STUD_MASS * np.array([stud_xy, stud_xy, 0.4 * R_BALL**2 + R_PIN**2])
    squared = np.square(STEM_HALF)
    moments += STEM_MASS * (
        (squared.sum() - squared) / 3 + (STEM_CENTER_Z - COM_Z) ** 2 * np.array([1, 1, 0])
    )
    return wp.mat33(*np.diag(moments).ravel())


def add_mount(builder: newton.ModelBuilder, position, rotation):
    mesh = make_mount_mesh()
    body = builder.add_body(
        xform=_transform(position, rotation),
        mass=MOUNT_MASS,
        com=wp.vec3(0.0, 0.0, COM_Z),
        inertia=_mount_inertia(),
    )
    cfg = _contact(0.55)
    builder.add_shape_cylinder(body, radius=DISC_RADIUS, half_height=DISC_HALF_HEIGHT, cfg=cfg)
    hx, hy, hz = STEM_HALF
    builder.add_shape_box(body, xform=_transform((0, 0, STEM_CENTER_Z)), hx=hx, hy=hy, hz=hz, cfg=cfg)
    for center in PIN_CENTERS:
        builder.add_shape_sphere(body, xform=_transform(center), radius=R_BALL, cfg=cfg)
        builder.add_shape_cylinder(
            body,
            xform=_transform((center[0], center[1], (PIN_Z - DISC_HALF_HEIGHT) / 2)),
            radius=R_BALL / 2,
            half_height=(-DISC_HALF_HEIGHT - PIN_Z) / 2,
            cfg=cfg,
        )

    # Optical coating on the front face. It adds no rigid or gel contact layer.
    optic = trimesh.creation.annulus(r_min=0.025, r_max=0.033, height=0.00005, sections=96)
    optic.apply_translation([0, 0, DISC_HALF_HEIGHT])
    visuals = [_visual(body, mesh, SILVER, 0.72), _visual(body, optic, (0.18, 0.45, 0.72), 0.40)]
    return body, _triangles(mesh), visuals


def _board_mesh(post, post_basis):
    """Skin the union of the boxes, clipping embedded faces at both plate surfaces."""
    thickness = BOARD_SIZE[2]
    plate = trimesh.creation.box(extents=BOARD_SIZE)
    plate.apply_translation([0, 0, -thickness / 2])
    plate.update_faces(plate.face_normals[:, 2] == 0)
    upper = post.vertices @ post_basis[:, 2] > np.mean(post.vertices @ post_basis[:, 2])
    post.update_faces(~upper[post.faces].all(axis=1))
    # Cut the vertical edges at the sloping underside.
    trim = (-thickness - post.vertices[upper, 2]) / post_basis[2, 2]
    post.vertices[upper] += trim[:, None] * post_basis[:, 2]
    underside = _flat_face(plate.vertices[plate.vertices[:, 2] < 0], [post.vertices[upper]], bottom=True)
    parts = [plate, post, underside]
    holes = []
    for k, length in enumerate(GROOVE_HALF_LENGTHS):
        ends = (R_POCKET + np.array([-length, length])[:, None]) * RADIAL[k]
        footprint = []
        for side in (-1, 1):
            # Each tilted square slab exposes a triangular prism above the plate.
            section = (side + np.arange(-1, 2)[:, None]) * TANGENT[k] * GROOVE_RISE
            section[1, 2] = GROOVE_RISE
            v = (ends[:, None, :] + section).reshape(6, 3)
            f = [[0, 1, 2], [3, 5, 4], [0, 3, 1], [1, 3, 4], [1, 4, 2], [2, 4, 5]]
            parts.append(trimesh.Trimesh(v, f, process=False))
            footprint.extend(v[[0, 3]] if side < 0 else v[[0, 2, 3, 5]])
        holes.append(np.array(footprint))
    parts.append(_flat_face(plate.vertices[plate.vertices[:, 2] == 0], holes))
    mesh = trimesh.util.concatenate(parts)
    mesh.merge_vertices()
    return mesh


def add_breadboard(builder: newton.ModelBuilder, origin, rotation, table_z):
    """Fixed link so FlashTac, MJWarp and the camera all use the same board-local frame."""
    pose = _transform(origin, rotation)
    body = builder.add_link(xform=pose)
    joint = builder.add_joint_fixed(parent=-1, child=body, parent_xform=pose)
    builder.add_articulation([joint])
    cfg = _contact(0.60)

    def box(center, half, basis):
        builder.add_shape_box(
            body,
            xform=_transform(center, basis),
            hx=half[0],
            hy=half[1],
            hz=half[2],
            cfg=cfg,
        )

    thickness = BOARD_SIZE[2]
    box([0, 0, -thickness / 2], np.array(BOARD_SIZE) / 2, np.eye(3))

    # Vertical pedestal with its top embedded in the tilted plate. Local X is
    # horizontal by construction, so only the Y edge needs a slope allowance.
    x = rotation[:, 0]
    up = np.array([0.0, 0.0, 1.0])
    upright = rotation.T @ np.column_stack((x, np.cross(up, x), up))
    post_half = 0.014
    top_z = origin[2] + (post_half * abs(rotation[2, 1]) - thickness) / rotation[2, 2]
    post_center = rotation.T @ np.array([0, 0, (top_z + table_z) / 2 - origin[2]])
    post_size = np.array([2 * post_half, 2 * post_half, top_z - table_z])
    box(post_center, post_size / 2, upright)
    post = trimesh.creation.box(extents=post_size)
    post.vertices = post.vertices @ upright.T + post_center

    for k, radial in enumerate(RADIAL):
        pocket = R_POCKET * radial
        frame = np.column_stack((radial, TANGENT[k], up))
        for side in (-1, 1):
            slope = frame @ rpy_to_matrix(side * pi / 4, 0, 0)
            # The top face starts exactly at the trough. Offset the slab centre
            # by its half thickness *along the face normal*, not along board Z.
            half_run = GROOVE_RISE / sqrt(2)
            center = pocket + half_run * (side * slope[:, 1] - slope[:, 2])
            box(center, (GROOVE_HALF_LENGTHS[k], half_run, half_run), slope)

    marker = trimesh.creation.box(extents=(0.011, 0.004, 0.0002))
    marker.apply_translation([BOARD_SIZE[0] / 2 - 0.006, 0, 0.0001])
    mesh = _board_mesh(post, upright)
    visuals = [_visual(body, mesh, BOARD_COLOR, 0.24), _visual(body, marker, (0.81, 0.61, 0.24), 0.58)]
    return body, _triangles(mesh), visuals
