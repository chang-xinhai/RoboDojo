"""C4 assets in metres, Z up. Case and pedestal origins are on the bench.

The slider frame is the centre of the grip, the vial frame its bottom centre.
USD and OBJ share these frames. The OBJ surfaces are for FlashTac and camera
rendering. Only the analytic proxies participate in rigid contact.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, sin
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import newton

CASE_ORIGIN = (0.380, 0.080, 0.750)
CASE_SIZE = (0.160, 0.130, 0.110)
BRACE_CENTER = (0.0, 0.075, 0.077)
BRACE_SIZE = (0.034, 0.022, 0.044)
TAB_CENTER = (0.0, -0.090, 0.075)
TAB_SIZE = (0.018, 0.022, 0.034)
TRAVEL = 0.022
CLEARANCE_TRAVEL = 0.013
CLIFF_WIDTH = 0.0025
VIAL_X = 0.0261  # under the +X rigid backing, not between opposing fingers
VIAL_RADIUS = 0.017
VIAL_HEIGHT = 0.095
VIAL_MASS = 0.065
STAND_HEIGHT = 0.008
STAND_RADIUS = 0.024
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
class GlassVial:
    pedestal: int
    vial: int

    def surfaces(self):
        triangles, visuals = _surfaces({self.vial: "c4_glass_vial"})
        visuals.append({
            "body": self.pedestal, "kind": "cylinder", "radius": STAND_RADIUS,
            "half_height": STAND_HEIGHT / 2, "local_xyz": (0, 0, STAND_HEIGHT / 2),
            "color": (0.08, 0.10, 0.13), "ir_albedo": 0.24,
        })
        return triangles, visuals


@lru_cache(maxsize=3)
def _mesh(name):
    import trimesh

    mesh = trimesh.load(MESH_DIR / f"{name}.obj", force="mesh", process=False)
    if not mesh.is_volume:
        raise ValueError(f"{name} must have closed outward-wound surfaces")
    return (np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32),
            mesh.visual.vertex_colors[:, :3])


def _surfaces(assets):
    # Blender writes one RGB triplet per vertex. Do not register these colour
    # partitions as extra collision shapes or independent tactile objects.
    triangles, visuals = {}, []
    for body, name in assets.items():
        vertices, faces, rgb = _mesh(name)
        triangles[body] = (vertices, faces)
        colors = rgb[faces[:, 0]]
        for color in np.unique(colors, axis=0):
            selected = faces[np.all(colors == color, axis=1)]
            indices, remap = np.unique(selected, return_inverse=True)
            visuals.append({
                "body": body, "kind": "mesh", "vertices": vertices[indices],
                "faces": remap.reshape(-1, 3).astype(np.int32),
                "color": tuple(color / 255.0), "ir_albedo": float(np.mean(color) / 255.0),
            })
    return triangles, visuals


def housing_back_y_m(s_m: float, origin=CASE_ORIGIN) -> float:
    """World -Y side of the 32 mm housing for a centred, vertical X pinch."""
    from ...robot.fr3_duo_builder import HardwareDimensions

    return origin[1] + TAB_CENTER[1] - s_m - HardwareDimensions().housing_size_x_m / 2


def vial_position_m(vial_clearance_mm: float, origin=CASE_ORIGIN):
    return (origin[0] + VIAL_X,
            housing_back_y_m(CLEARANCE_TRAVEL, origin) - vial_clearance_mm * 0.001 - VIAL_RADIUS,
            origin[2] + STAND_HEIGHT)


def _transform(xyz):
    import warp as wp

    return wp.transform(wp.vec3(*xyz), wp.quat_identity())


def _contact(mu):
    import newton

    return newton.ModelBuilder.ShapeConfig(
        density=0.0, mu=mu, ke=40000.0, kd=250.0, restitution=0.0,
        margin=0.0, gap=0.0, has_shape_collision=True, has_particle_collision=False,
    )


def _fixed(builder, name, xyz):
    pose = _transform(xyz)
    body = builder.add_link(xform=pose, label=name)
    joint = builder.add_joint_fixed(parent=-1, child=body, parent_xform=pose)
    return body, joint


def _box(builder, body, center, size, cfg, label=None):
    builder.add_shape_box(
        body, xform=_transform(center), hx=size[0] / 2, hy=size[1] / 2, hz=size[2] / 2,
        cfg=cfg, label=label,
    )


def _inertia(moments):
    import warp as wp

    return wp.mat33(*np.diag(moments).ravel())


# Lump the grip, sliding block and joining tenon at their respective centroids.
# Coordinates are relative to the grip. The guides stay fixed to the case.
SLIDER_PARTS = (
    ((0.0, 0.0, 0.0), TAB_SIZE, 0.034),
    ((0.0, 0.0, -0.034), (0.036, 0.016, 0.016), 0.060),
    ((0.0, 0.0, -0.0215), (0.014, 0.014, 0.009), 0.005),
)


def _slider_properties():
    mass = sum(m for _, _, m in SLIDER_PARTS)
    z = sum(p[2] * m for p, _, m in SLIDER_PARTS) / mass
    inertia = np.zeros(3)
    for p, size, m in SLIDER_PARTS:
        square = np.square(size)
        inertia += m * ((square.sum() - square) / 12 + (p[2] - z) ** 2 * np.array([1, 1, 0]))
    return mass, z, inertia


def add_enclosure_and_latch(
    builder: "newton.ModelBuilder", origin=CASE_ORIGIN, *, detent=Detent(),
) -> EnclosureLatch:
    """Build the bolted case and guided slider. Call the returned apply() each substep."""
    import warp as wp

    case, fixed = _fixed(builder, "c4_enclosure", origin)
    cfg = _contact(0.55)
    # The rear wall steps in to +55 mm above the foot, clearing the left fingers.
    for center, size in (
        ((0, 0, 0.005), (CASE_SIZE[0], CASE_SIZE[1], 0.010)),
        ((0, -0.005, 0.060), (CASE_SIZE[0], 0.120, CASE_SIZE[2] - 0.010)),
        ((0, 0.071, 0.048), (0.046, 0.032, 0.014)),
        ((0, -0.095, 0.029), (0.050, 0.060, 0.004)),
        ((0, -0.0685, 0.041), (0.050, 0.007, 0.020)),
        ((0, -0.1235, 0.041), (0.040, 0.005, 0.020)),
        ((-0.0365, -0.094, 0.040), (0.027, 0.012, 0.018)),
        ((0.022, -0.0965, 0.040), (0.006, 0.049, 0.018)),
        ((0, -0.0655, 0.070), (0.043, 0.001, 0.014)),
    ):
        _box(builder, case, center, size, cfg)
    _box(builder, case, BRACE_CENTER, BRACE_SIZE, cfg, "c4_brace_handle")
    rail_rotation = wp.quat(0.70710678, 0.0, 0.0, 0.70710678)
    for side in (-1, 1):
        builder.add_shape_cylinder(
            case, xform=wp.transform(wp.vec3(side*0.012, -0.0965, 0.041), rail_rotation),
            radius=0.003, half_height=0.0245, cfg=cfg,
        )
        # The pivot heads project farther into the hand sweep than the wall.
        half_angle = -side * atan2(7, 30) / 2
        builder.add_shape_box(
            case, xform=wp.transform(wp.vec3(side*0.0355, -0.069, 0.079),
                                     wp.quat(0.0, sin(half_angle), 0.0, cos(half_angle))),
            hx=0.004, hy=0.001, hz=0.019, cfg=cfg,
        )
        for x, z in ((0.039, 0.064), (0.032, 0.094)):
            _box(builder, case, (side*x, -0.0665, z), (0.016, 0.003, 0.019 if z < 0.08 else 0.013), cfg)
            for y, radius, depth in ((-0.0706, 0.0046, 0.0012), (-0.0717, 0.0023, 0.001)):
                builder.add_shape_cylinder(
                    case, xform=wp.transform(wp.vec3(side*x, y, z), rail_rotation),
                    radius=radius, half_height=depth/2, cfg=cfg,
                )

    mass, z, inertia = _slider_properties()
    slider = builder.add_link(
        xform=_transform(np.add(origin, TAB_CENTER)), label="c4_latch_slider",
        mass=mass, com=wp.vec3(0.0, 0.0, z), inertia=_inertia(inertia),
    )
    for center, size, _ in SLIDER_PARTS:
        _box(builder, slider, center, size, cfg)
    _box(builder, slider, (-0.0195, 0.0045, -0.034), (0.003, 0.027, 0.009), cfg)
    # The parent filter excludes internal guide/bushing contact only. The hands
    # and vial still collide. A light viscous loss is separate from the detent.
    joint = builder.add_joint_prismatic(
        parent=case, child=slider, parent_xform=_transform(TAB_CENTER),
        axis=wp.vec3(0.0, -1.0, 0.0), limit_lower=0.0, limit_upper=TRAVEL,
        target_ke=0.0, target_kd=0.0, damping=0.35, armature=0.0,
        collision_filter_parent=True, label="c4_overcenter",
    )
    builder.add_articulation([fixed, joint])
    return EnclosureLatch(case, slider, joint, builder.joint_q_start[joint],
                          builder.joint_qd_start[joint], detent)


def add_glass_vial(
    builder: "newton.ModelBuilder", vial_clearance_mm: float = 9.0, origin=CASE_ORIGIN,
) -> GlassVial:
    """Free 65 g equivalent cylinder, tangent to a flat seat with no retaining lip."""
    import warp as wp

    x, y, z = vial_position_m(vial_clearance_mm, origin)
    stand, fixed = _fixed(builder, "c4_vial_pedestal", (x, y, origin[2]))
    builder.add_articulation([fixed])
    builder.add_shape_cylinder(
        stand, xform=_transform((0, 0, STAND_HEIGHT / 2)), radius=STAND_RADIUS,
        half_height=STAND_HEIGHT / 2, cfg=_contact(0.60),
    )
    transverse = VIAL_MASS * (3 * VIAL_RADIUS**2 + VIAL_HEIGHT**2) / 12
    axial = VIAL_MASS * VIAL_RADIUS**2 / 2
    vial = builder.add_body(
        xform=_transform((x, y, z)), label="c4_glass_vial", mass=VIAL_MASS,
        com=wp.vec3(0.0, 0.0, VIAL_HEIGHT / 2), inertia=_inertia((transverse, transverse, axial)),
    )
    builder.add_shape_cylinder(
        vial, xform=_transform((0, 0, VIAL_HEIGHT / 2)), radius=VIAL_RADIUS,
        half_height=VIAL_HEIGHT / 2, cfg=_contact(0.42),
    )
    return GlassVial(stand, vial)
