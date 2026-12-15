"""C4 assets in metres, Z up. Case and tray origins are on the bench.

The slider frame is the centre of the grip, the vial frame its bottom centre.
USD and OBJ share these frames. The OBJ surfaces are for FlashTac and camera
rendering. Only the analytic proxies participate in rigid contact.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import newton

CASE_ORIGIN = (0.380, 0.080, 0.750)
CASE_SIZE = (0.160, 0.130, 0.110)
CASE_MASS = 1.40
CASE_MU = 0.50
BRACE_CENTER = (0.0, 0.075, 0.077)
BRACE_SIZE = (0.034, 0.022, 0.044)
HOUSING_HALF_DEPTH = 0.016
BRACE_STOP_SIZE = (BRACE_SIZE[0] + 0.006, 0.0035, BRACE_SIZE[2])
BRACE_STOP_OFFSET = HOUSING_HALF_DEPTH + 0.0005 + BRACE_STOP_SIZE[1] / 2
TAB_CENTER = (0.0, -0.090, 0.075)
TAB_SIZE = (0.018, 0.022, 0.034)
TRAVEL = 0.038
CLEARANCE_TRAVEL = 0.013
CLIFF_WIDTH = 0.0025
VIAL_RADIUS = 0.016
VIAL_HEIGHT = 0.095
VIAL_MASS = 0.065
VIAL_MU = 0.40
VIAL_PITCH = (0.038, 0.037)
TRAY_SIZE = (0.124, 0.084, 0.004)
TRAY_HEIGHT = TRAY_SIZE[2]
# Linear RGB shared by the USD reagent variants and the RGB camera meshes.
REAGENTS = {"Amber": (0.85, 0.255, 0.018), "Teal": (0.015, 0.425, 0.38),
            "Cobalt": (0.034, 0.155, 0.61)}
RACK_FILLS = ("Amber", "Teal", "Cobalt", "Cobalt", "Amber", "Teal")
MESH_DIR = Path(__file__).resolve().parents[3] / "assets" / "meshes"


def overcenter_latch_force_n(s_m: float, s_crit_m: float = 0.009, f_peak_n: float = 14.0) -> float:
    """Positive resistance magnitude. C1 at lock, dead centre and release.

    The falling branch takes 8 ms at 0.3125 m/s. This same scalar function
    runs in Python and compiles into the Warp force kernel.
    """
    if s_m <= 0.0 or s_m >= s_crit_m + CLIFF_WIDTH:
        return 0.0
    if s_m <= s_crit_m:
        u = s_m / s_crit_m
        return f_peak_n * u * u * (3.0 - 2.0 * u)
    v = (s_crit_m + CLIFF_WIDTH - s_m) / CLIFF_WIDTH
    return f_peak_n * v * v * (3.0 - 2.0 * v)


@dataclass(frozen=True)
class Detent:
    s_crit_m: float = 0.009
    f_peak_n: float = 14.0

    @classmethod
    def sample(cls, rng: np.random.Generator, hidden_randomization: dict) -> "Detent":
        """Sample once per reset using the task's seeded generator."""
        return cls(
            0.001 * rng.uniform(*hidden_randomization["s_crit_mm"]),
            rng.uniform(*hidden_randomization["f_peak_n"]),
        )


@lru_cache(maxsize=1)
def _detent_kernel():
    import warp as wp

    curve = wp.func(overcenter_latch_force_n)

    @wp.kernel
    def apply_detent(
        q: wp.array(dtype=float), q_idx: int, dof_idx: int,
        critical: float, peak: float, joint_f: wp.array(dtype=float),
    ):
        # This passive joint owns just its own effort slot. Do not accumulate
        # across substeps, or overwrite FlashTac's separate body wrenches.
        joint_f[dof_idx] = -curve(q[q_idx], critical, peak)

    return apply_detent


@dataclass(frozen=True)
class EnclosureLatch:
    enclosure: int
    slider: int
    joint: int
    q_idx: int
    dof_idx: int
    detent: Detent

    def apply(self, state: "newton.State", control: "newton.Control") -> None:
        """Call after setting arm commands and before *each* 1 kHz solver step."""
        import warp as wp

        wp.launch(
            _detent_kernel(), dim=1, device=state.joint_q.device,
            inputs=[state.joint_q, self.q_idx, self.dof_idx,
                    float(self.detent.s_crit_m), float(self.detent.f_peak_n)],
            outputs=[control.joint_f],
        )

    def surfaces(self):
        """Return (body -> FlashTac triangles, camera visuals) in link frames."""
        return _surfaces({self.enclosure: "c4_enclosure_base", self.slider: "c4_latch_tab"})


@dataclass(frozen=True)
class GlassVialRack:
    tray: int
    vials: tuple[int, ...]
    init_positions: np.ndarray

    @property
    def vial(self):
        """Centre bottle in the row nearest the latch."""
        return self.vials[1]

    @property
    def pedestal(self):
        return self.tray

    def surfaces(self):
        triangles, visuals = _surfaces({self.tray: "c4_vial_tray"})
        for body, fill in zip(self.vials, RACK_FILLS, strict=True):
            surfaces, parts = _surfaces({body: "c4_glass_vial"}, fill)
            triangles.update(surfaces)
            visuals.extend(parts)
        return triangles, visuals


@lru_cache(maxsize=4)
def _mesh(name):
    import trimesh

    mesh = trimesh.load(MESH_DIR / f"{name}.obj", force="mesh", process=False)
    if not mesh.is_volume:
        raise ValueError(f"{name} must have closed outward-wound surfaces")
    return (np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32),
            mesh.visual.vertex_colors[:, :3])


@lru_cache(maxsize=4)
def _partitions(name):
    vertices, faces, rgb = _mesh(name)
    if name == "c4_glass_vial":
        # A shared ring of vertices sits exactly at the meniscus. Use the
        # upper vertex of each triangle for a level fill line in RGB views.
        top = np.argmax(vertices[faces, 2], axis=1)
        colors = rgb[faces[np.arange(len(faces)), top]]
    else:
        colors = rgb[faces[:, 0]]
    parts = []
    for color in np.unique(colors, axis=0):
        selected = faces[np.all(colors == color, axis=1)]
        indices, remap = np.unique(selected, return_inverse=True)
        parts.append((vertices[indices], remap.reshape(-1, 3).astype(np.int32), color / 255.0))
    return parts


def _surfaces(assets, fill=None):
    # Blender writes one RGB triplet per vertex. Do not register these colour
    # partitions as extra collision shapes or independent tactile objects.
    triangles, visuals = {}, []
    for body, name in assets.items():
        triangles[body] = _mesh(name)[:2]
        for vertices, faces, rgb in _partitions(name):
            color = rgb
            if fill and np.allclose(rgb, REAGENTS["Amber"], atol=1/255):
                color = REAGENTS[fill]
            visuals.append({
                "body": body, "kind": "mesh", "vertices": vertices, "faces": faces,
                "color": tuple(color), "ir_albedo": float(np.mean(color)),
            })
    return triangles, visuals


def housing_back_y_m(s_m: float, origin=CASE_ORIGIN) -> float:
    """World -Y side of the 32 mm housing for a centred, vertical X pinch."""
    return origin[1] + TAB_CENTER[1] - s_m - HOUSING_HALF_DEPTH


def vial_positions_m(vial_clearance_mm: float, origin=CASE_ORIGIN) -> np.ndarray:
    """Bottom centres, row nearest the latch first, increasing X within each row."""
    front = housing_back_y_m(CLEARANCE_TRAVEL, origin) - 0.001 * vial_clearance_mm
    dx, dy = VIAL_PITCH
    return np.array([(origin[0] + col * dx, front - VIAL_RADIUS - row * dy, origin[2] + TRAY_HEIGHT)
                     for row in range(2) for col in (-1, 0, 1)])


def vial_position_m(vial_clearance_mm: float, origin=CASE_ORIGIN):
    return tuple(vial_positions_m(vial_clearance_mm, origin)[1])


def _transform(xyz):
    import warp as wp

    return wp.transform(wp.vec3(*xyz), wp.quat_identity())


def _contact(mu):
    import newton

    return newton.ModelBuilder.ShapeConfig(
        density=0.0, mu=mu, ke=40000.0, kd=250.0, restitution=0.0,
        margin=0.0, gap=0.0, has_shape_collision=True, has_particle_collision=False,
    )


def _box(builder, body, center, size, cfg, label=None):
    builder.add_shape_box(
        body, xform=_transform(center), hx=size[0] / 2, hy=size[1] / 2, hz=size[2] / 2,
        cfg=cfg, label=label,
    )


def _inertia(moments):
    import warp as wp

    return wp.mat33(*np.diag(moments).ravel())


def _box_moments(size, mass):
    square = np.square(size)
    return mass * (square.sum() - square) / 12


# Grip, drawbar and crosshead in the grip frame. The bearing axis is 76 mm
# behind the grip, at local case Y = -14 mm locked and -52 mm fully open.
SLIDER_PARTS = (
    ((0.0, 0.0, 0.0), TAB_SIZE, 0.034),
    ((0.0, 0.040, 0.0), (0.010, 0.058, 0.009), 0.014),
    ((0.0, 0.076, 0.0), (0.036, 0.014, 0.012), 0.051),
)


def _slider_properties():
    mass = sum(m for _, _, m in SLIDER_PARTS)
    y = sum(p[1] * m for p, _, m in SLIDER_PARTS) / mass
    inertia = np.zeros(3)
    for p, size, m in SLIDER_PARTS:
        inertia += _box_moments(size, m) + m * (p[1] - y)**2 * np.array([1, 0, 1])
    return mass, y, inertia


def add_enclosure_and_latch(
    builder: "newton.ModelBuilder", origin=CASE_ORIGIN, *, detent=Detent(),
) -> EnclosureLatch:
    """A free case and its passive prismatic child share one articulation."""
    import warp as wp

    # add_body would immediately close a one-link articulation. Keep this
    # free joint open until the prismatic child has been registered.
    case = builder.add_link(
        xform=_transform(origin), label="c4_enclosure", mass=CASE_MASS,
        com=wp.vec3(0, 0, CASE_SIZE[2] / 2), inertia=_inertia(_box_moments(CASE_SIZE, CASE_MASS)),
    )
    free = builder.add_joint_free(child=case, label="c4_case_free")
    cfg = _contact(CASE_MU)
    for x in (-0.065, 0.065):
        for y in (-0.051, 0.051):
            _box(builder, case, (x, y, 0.0015), (0.022, 0.020, 0.003), cfg)
    # Leave an open 44 mm wide slideway between the two cheeks.
    for center, size in (
        ((0, 0, 0.0065), (0.160, 0.130, 0.007)),
        ((0, -0.005, 0.032), (0.160, 0.120, 0.044)),
        ((0, 0.028, 0.082), (0.044, 0.054, 0.056)),
        ((0, 0.070, 0.048), (0.046, 0.030, 0.014)),
    ):
        _box(builder, case, center, size, cfg)
    grip_cfg = _contact(0.85)
    _box(builder, case, BRACE_CENTER, BRACE_SIZE, grip_cfg, "c4_brace_handle")
    for side in (-1, 1):
        _box(builder, case, (side * 0.051, -0.005, 0.082), (0.058, 0.120, 0.056), cfg)
        builder.add_shape_cylinder(
            case, xform=wp.transform(wp.vec3(side * 0.012, -0.032, TAB_CENTER[2]),
                                     wp.quat(0.70710678, 0, 0, 0.70710678)),
            radius=0.003, half_height=0.031, cfg=cfg,
        )
        _box(builder, case, (side * 0.012, -0.0625, TAB_CENTER[2]), (0.012, 0.005, 0.018), cfg)
        # 33 mm between stops for the 32 mm housing. The +Y return takes
        # load when the case moves toward -Y, the -Y flange arrests rebound.
        x, y, z = BRACE_CENTER
        _box(builder, case, (x, y + side * BRACE_STOP_OFFSET, z), BRACE_STOP_SIZE,
             grip_cfg, "c4_brace_flange" if side < 0 else "c4_brace_return")
        _box(builder, case, (x, y + side * 0.01375, z), (0.028, 0.0055, 0.036), grip_cfg)

    mass, y, inertia = _slider_properties()
    slider = builder.add_link(
        xform=_transform(np.add(origin, TAB_CENTER)), label="c4_latch_slider",
        mass=mass, com=wp.vec3(0.0, y, 0.0), inertia=_inertia(inertia),
    )
    for center, size, _ in SLIDER_PARTS:
        _box(builder, slider, center, size, grip_cfg)
    joint = builder.add_joint_prismatic(
        parent=case, child=slider, parent_xform=_transform(TAB_CENTER),
        axis=wp.vec3(0.0, -1.0, 0.0), limit_lower=0.0, limit_upper=TRAVEL,
        # Near-critical end stops at the 1 kHz physics rate. The default
        # soft limits let the released crosshead travel beyond its rails.
        limit_ke=450000.0, limit_kd=1800.0,
        target_ke=0.0, target_kd=0.0, damping=0.35, armature=0.0,
        collision_filter_parent=True, label="c4_overcenter",
    )
    builder.add_articulation([free, joint])
    return EnclosureLatch(case, slider, joint, builder.joint_q_start[joint],
                          builder.joint_qd_start[joint], detent)


def add_glass_vial_rack(
    builder: "newton.ModelBuilder", vial_clearance_mm: float = 9.0, origin=CASE_ORIGIN,
) -> GlassVialRack:
    """Six independent free bodies on a single fixed, lipless drip tray."""
    import warp as wp

    positions = vial_positions_m(vial_clearance_mm, origin)
    pose = _transform((origin[0], positions[:, 1].mean(), origin[2]))
    tray = builder.add_link(xform=pose, label="c4_vial_tray")
    fixed = builder.add_joint_fixed(parent=-1, child=tray, parent_xform=pose)
    builder.add_articulation([fixed])
    _box(builder, tray, (0, 0, TRAY_HEIGHT / 2), TRAY_SIZE, _contact(VIAL_MU))

    transverse = VIAL_MASS * (3 * VIAL_RADIUS**2 + VIAL_HEIGHT**2) / 12
    axial = VIAL_MASS * VIAL_RADIUS**2 / 2
    inertia = _inertia((transverse, transverse, axial))
    cfg = _contact(VIAL_MU)
    vials = []
    for index, position in enumerate(positions):
        body = builder.add_body(
            xform=_transform(position), label=f"c4_glass_vial_{index}", mass=VIAL_MASS,
            com=wp.vec3(0, 0, VIAL_HEIGHT / 2), inertia=inertia,
        )
        builder.add_shape_cylinder(
            body, xform=_transform((0, 0, VIAL_HEIGHT / 2)), radius=VIAL_RADIUS,
            half_height=VIAL_HEIGHT / 2, cfg=cfg,
        )
        vials.append(body)
    return GlassVialRack(tray, tuple(vials), positions)


# Existing single-vial callers can still follow the centre of row one.
GlassVial = GlassVialRack
add_glass_vial = add_glass_vial_rack
STAND_HEIGHT = TRAY_HEIGHT
VIAL_X = 0.0
