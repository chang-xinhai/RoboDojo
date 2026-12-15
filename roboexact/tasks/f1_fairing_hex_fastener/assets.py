"""F1 in metres. +X goes through the paint, local stud +Z points at its tip.

Each add_* returns (body, tactile triangles, visual shapes) as in G7. The
fixture includes both tactile pads' targets. The hose has its own fixed body:
register it separately and check its contact loads every physics substep.
"""

from __future__ import annotations

from functools import lru_cache
from math import acos, cos, pi, sin, sqrt
from pathlib import Path

import newton
import numpy as np
import trimesh
import warp as wp

from ...robot.kinematics import matrix_to_quat_xyzw, rpy_to_matrix

MESH_DIR = Path(__file__).resolve().parents[3] / "assets" / "meshes"
TABLE_Z = 0.750
FAIRING_X = 0.380
SLOT_Z = 0.910
FAIRING_ORIGIN = (FAIRING_X, 0.0, SLOT_Z)
SLOT_OFFSETS_Y = (-0.028, 0.028)
WALL_THICKNESS = 0.006
BORE_DIAMETER = 0.016
BOSS_BASE_X = 0.0115  # relative to the painted face
HEX_FLATS_M = 0.012
DUMMY_RADIUS = 0.0064
BOSS_HEIGHT = 0.0065
BRAKE_LINE_X, BRAKE_LINE_Z = 0.425, 0.865
BRAKE_OFFSET = np.array([BRAKE_LINE_X - FAIRING_X, 0.0, BRAKE_LINE_Z - SLOT_Z])
BRAKE_RADIUS = 0.004
MAX_BRAKE_LINE_FORCE_N = 2.5
PULL_OUT_RETENTION_N = 15.0
TRAY_ORIGIN = (0.300, -0.260, TABLE_Z)
STUD_GRIP_HALF = (0.016, 0.016, 0.018)
STUD_SHAFT_LENGTH = 0.022
STUD_GUIDE_RADIUS = 0.00725
STUD_CROSSBAR_SPAN = 0.018
STUD_GRIP_Z = TABLE_Z + 0.031 + STUD_GRIP_HALF[2]
STUD_ORIGIN = (*TRAY_ORIGIN[:2], STUD_GRIP_Z)
PICKUP_ROTATION = np.diag([1., -1., -1.])
INSERT_ROTATION = rpy_to_matrix(0, pi/2, 0)
SEATED_GRIP_X = -0.030
SILVER, RED, GRAPHITE = (0.73,0.76,0.80), (0.58,0.018,0.024), (0.07,0.085,0.105)
_X = rpy_to_matrix(0, pi/2, 0)
_Y = rpy_to_matrix(-pi/2, 0, 0)


def sample_poses(rng: np.random.Generator, bounds):
    """Pass a seeded generator and a difficulty row. Slot is private task state."""
    def offset(key, n):
        return rng.uniform(-bounds[key], bounds[key], n) * .001

    def yaw(key):
        return rpy_to_matrix(0, 0, np.deg2rad(rng.uniform(-bounds[key], bounds[key])))

    origin = np.array(FAIRING_ORIGIN) + np.r_[offset("fairing_xy_mm",2),offset("fairing_z_mm",1)]
    pickup = np.array(STUD_ORIGIN) + np.r_[offset("stud_xy_mm",2),0.]
    return dict(true_slot=int(rng.integers(2)), origin=origin, rotation=yaw("fairing_yaw_deg"),
                stud_position=pickup, stud_rotation=yaw("stud_yaw_deg") @ PICKUP_ROTATION)


def _triangles(mesh):
    if not mesh.is_volume:
        raise ValueError("F1 needs a watertight, consistently outward wound surface")
    return np.asarray(mesh.vertices,np.float32),np.asarray(mesh.faces,np.int32)


@lru_cache(maxsize=5)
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


def _visual(body,mesh,color,ir_albedo):
    vertices,faces = _triangles(mesh)
    return dict(body=body,kind="mesh",vertices=vertices,faces=faces,color=color,ir_albedo=ir_albedo)


def _transform(p,rot=None):
    q = wp.quat_identity() if rot is None else wp.quat(*matrix_to_quat_xyzw(rot))
    return wp.transform(wp.vec3(*p),q)


def _contact(mu):
    return newton.ModelBuilder.ShapeConfig(
        density=0., mu=mu, ke=40000., kd=250., restitution=0., margin=0., gap=0.,
        has_shape_collision=True, has_particle_collision=False,
    )


def _fixed(builder,origin,rotation,label):
    pose = _transform(origin,rotation)
    body = builder.add_link(xform=pose,label=label)
    joint = builder.add_joint_fixed(parent=-1,child=body,parent_xform=pose)
    builder.add_articulation([joint])
    return body


class _Shapes:
    """Primitive dimensions below follow the machine drawing in mm."""

    def __init__(self,builder,body,mu):
        self.builder, self.body, self.cfg = builder,body,_contact(mu)

    def box(self,center,size):
        hx,hy,hz = np.asarray(size)*.0005
        self.builder.add_shape_box(self.body, xform=_transform(np.asarray(center)*.001),
                                   hx=hx,hy=hy,hz=hz,cfg=self.cfg)

    def cylinder(self,center,r,h,rotation=None):
        self.builder.add_shape_cylinder(self.body, xform=_transform(np.asarray(center)*.001,rotation),
                                        radius=r*.001,half_height=h*.0005,cfg=self.cfg)

    def hull(self,points):
        # Convex cells for the flats, curved strips and undercuts only. Never
        # convexify a whole socket, which would seal its entry and capture gap.
        hull = trimesh.convex.convex_hull(np.asarray(points,dtype=float)*.001)
        center = hull.bounds.mean(axis=0)
        vertices,faces = _triangles(hull.apply_translation(-center))
        mesh = newton.Mesh(vertices,faces.ravel(),compute_inertia=False)
        self.builder.add_shape_convex_hull(self.body,xform=_transform(center),mesh=mesh,cfg=self.cfg)


def _socket(shapes,cy,dummy):
    # Split the curved part of the bore at each edge of the horizontal
    # keyway. Convex chords never span the slot. Maximum sagitta <0.25 mm.
    for x0,x1,r0,r1 in [(0,1,9,8),(1,6,8,8),(6,7.6,4,4)]:
        mid,dx = (x0+x1)/2,x1-x0
        for s in (-1,1):
            shapes.box((mid,cy+s*11.3,0),(dx,3.4,26))
        for sign in (-1,1):
            rings = []
            for x,r in [(x0,r0),(x1,r1)]:
                arc = [(r*sin(a), r*cos(a)) for a in np.linspace(-acos(1.6/r),acos(1.6/r),7)]
                rings.append([(x,cy+y,sign*z) for y,z in [(-9.6,1.6),*arc,(9.6,1.6)]])
            for i in range(len(rings[0])-1):
                shapes.hull([(x,y,h) for ring in rings for x,y,z in ring[i:i+2] for h in (z,sign*13)])
    for s in (-1,1):
        shapes.box((9,cy+s*11.5,0),(2.8,3,26))
        shapes.box((9,cy,s*11.5),(2.8,20,3))
    shapes.box((10.95,cy,0),(1.1,26,26))
    if dummy:
        shapes.box((8.4,cy,9.1),(1.6,4,1.8))


def _skin(y):
    u = max(0,abs(y)-48)/96
    return 24*u*u, 6*sqrt(1+(.5*u)**2)


def _shroud(shapes):
    shapes.box((3,0,-61.5),(6,96,97))
    shapes.box((3,0,15.6),(6,96,5.2))
    shapes.box((3,0,0),(6,30,26))
    shapes.box((8,0,16.05),(4,96,4.1))
    shapes.hull([(x,y,z) for y in (48,66) for x in (sum(_skin(y)),10) for z in (14,18.1)])
    for s in (-1,1):
        shapes.box((3,44.5*s,0),(6,7,26))
        stations = [-144,-132,-114,-100,-84,-70,-60,-52,-48] if s<0 else [48,66,78,96,114,132,144]
        for a,b in zip(stations,stations[1:]):
            cell = []
            for y in (a,b):
                x,t = _skin(y)
                top = np.interp(y,[-144,-100,-70,-52,66,78,144],[129.5,129.5,64,18.2,18.2,4,4])
                cell.extend((u,y,z) for u in (x,x+t) for z in (-110,top))
            shapes.hull(cell)
        high = 129.5 if s<0 else -39
        shapes.box((79,s*147,(high-110)/2),(110,6,high+110))
        shapes.hull([(u,y*s,z) for y in (114,132) for u in (sum(_skin(y)),33) for z in (-53,-37)])
    shapes.box((45,0,132.25),(90,300,5.5))
    shapes.box((112,141,132.25),(44,18,5.5))
    shapes.box((126,147,45.25),(16,6,168.5))


def _stand(shapes,dz):
    # Keep the base seated as the fairing Z changes. All positions are still
    # in the frame at the two socket mouths.
    parts = []
    def block(center,size):
        shapes.box(center,size)
        mesh = trimesh.creation.box(extents=np.asarray(size)*.001)
        parts.append(mesh.apply_translation(np.asarray(center)*.001))

    block((55,0,-154-dz),(150,300,12))
    for s in (-1,1):
        block((38,100*s,-129-dz/2),(68,24,38+dz))
        for x,y,r,d in [(0,125,5,3.5),(125,125,5,3.5),(94,100,4,3)]:
            center = (x,y*s,-148-dz+d/2)
            shapes.cylinder(center,r,d)
            screw = trimesh.creation.cylinder(radius=r*.001,height=d*.001)
            parts.append(screw.apply_translation(np.asarray(center)*.001))
    return trimesh.util.concatenate(parts)


def configure_assembly_usd(root,true_slot,dz_m=0.):
    """Apply to the referenced /Asset prim on the episode stage, before posing it."""
    from pxr import Gf, UsdGeom

    if true_slot not in (0,1):
        raise ValueError("Invalid F1 slot")
    root.GetVariantSets().GetVariantSet("true_slot").SetVariantSelection(str(int(true_slot)))
    for prim in root.GetChildren():
        name = prim.GetName()
        if not name.startswith(("Bench_", "SocketCap", "Riser")):
            continue
        xf = UsdGeom.Xformable(prim)
        op = xf.MakeMatrixXform()
        m = Gf.Matrix4d(1)
        if name.startswith("Riser"):
            m.SetScale(Gf.Vec3d(1,1,1+dz_m/.038))
            m.SetTranslateOnly(Gf.Vec3d(0,0,.110*dz_m/.038))
        else:
            m.SetTranslate(Gf.Vec3d(0,0,-dz_m))
        op.Set(m)


def add_fairing_fixture(builder: newton.ModelBuilder,origin=FAIRING_ORIGIN,rotation=None,
                        true_slot=0, table_z=TABLE_Z):
    """Fixed wall and two solid tactile targets, returned in one local frame."""
    if true_slot not in (0,1):
        raise ValueError("true_slot must be 0 or 1")
    body = _fixed(builder,origin,rotation,"f1_fairing_shroud")
    shapes = _Shapes(builder,body,.52)
    _shroud(shapes)
    stand = _stand(shapes,(origin[2]-table_z-.160)*1000)
    wall = make_fairing_wall_mesh()
    visuals = [_visual(body,wall,RED,.29),_visual(body,stand,GRAPHITE,.23)]
    parts = [wall,stand]
    for i,y in enumerate(SLOT_OFFSETS_Y):
        dummy = i!=true_slot
        _socket(shapes,y*1000,dummy)
        boss = (make_dummy_boss_mesh() if dummy else make_hex_boss_mesh()).copy()
        boss.apply_translation((BOSS_BASE_X,y,0.))
        if dummy:
            shapes.cylinder(((BOSS_BASE_X+BOSS_HEIGHT/2)*1000,y*1000,0),
                            DUMMY_RADIUS*1000,BOSS_HEIGHT*1000,_X)
            stop = trimesh.creation.box(extents=(.0016,.004,.0018))
            stop.apply_translation((.0084,y,.0091))
            parts.append(stop)
            visuals.append(_visual(body,stop,GRAPHITE,.18))
        else:
            shapes.hull(boss.vertices*1000)
        parts.append(boss)
        visuals.append(_visual(body,boss,SILVER,.67))
    return body,_triangles(trimesh.util.concatenate(parts)),visuals


def add_brake_line(builder: newton.ModelBuilder,origin=FAIRING_ORIGIN,rotation=None):
    """Takes the *fairing* pose, so hose displacement and yaw cannot drift."""
    rotation = np.eye(3) if rotation is None else np.asarray(rotation)
    body = _fixed(builder,np.asarray(origin)+rotation@BRAKE_OFFSET,rotation,"f1_brake_line")
    shapes = _Shapes(builder,body,.48)
    shapes.cylinder((0,0,0),4,144,_Y)
    for s in (-1,1):
        prev = None
        for y in np.linspace(72,100,6):
            t = (y-72)/28
            x = -5*t*t*(3-2*t)
            slope = -30*t*(1-t)/28
            dr = 4/sqrt(1+slope*slope)
            ring = [(x+dr*cos(a),s*(y-slope*dr*cos(a)),4*sin(a)) for a in np.arange(16)*pi/8]
            if prev is not None:
                shapes.hull(prev+ring)
            prev = ring
        for a,b,r in [(100,100.8,4),(100.8,102,5.1),(102,113,5.4),(113,115.5,4)]:
            shapes.cylinder((-5,s*(a+b)/2,0),r,b-a,_Y)
        for a,b,r in [(-12,.1,7.5),(.1,1.1,6.5),(1.1,4.3,5.4)]:
            shapes.cylinder(((a+b)/2,s*123,0),r,b-a,_X)
    mesh = make_brake_line_mesh()
    return body,_triangles(mesh),[_visual(body,mesh,(.94,.11,.018),.36)]


def add_fastener_stud(builder: newton.ModelBuilder,position=STUD_ORIGIN,rotation=PICKUP_ROTATION):
    """One free titanium part. Flutes remain resolved on the FlashTac surface."""
    mesh = make_fastener_stud_mesh()
    inertia = mesh.moment_inertia*4430.
    body = builder.add_body(xform=_transform(position,rotation),mass=mesh.volume*4430.,
                            com=wp.vec3(*mesh.center_mass),inertia=wp.mat33(*inertia.ravel()),
                            label="f1_fastener_stud")
    shapes = _Shapes(builder,body,.59)
    for a,b,r in [(-18,18,16),(18,27.85,6.75),(27.85,35.6,7.25),(35.6,40,3.5)]:
        shapes.cylinder((0,0,(a+b)/2),r,b-a)
    for s in (-1,1):
        shapes.box((0,s*6.25,38.9),(2.4,5.5,1.8))
    return body,_triangles(mesh),[_visual(body,mesh,SILVER,.71)]


def add_parts_tray(builder: newton.ModelBuilder,origin=TRAY_ORIGIN,rotation=None):
    """The 24 mm hollow keeper supports the grip, leaving the pilot off the floor."""
    body = _fixed(builder,origin,rotation,"f1_parts_tray")
    shapes = _Shapes(builder,body,.58)
    parts = []
    for center,size in [((0,0,3),(106,140,6)),((0,68,9),(106,4,6)),((0,-68,9),(106,4,6)),
                        ((51,0,9),(4,132,6)),((-51,0,9),(4,132,6))]:
        shapes.box(center,size)
        block = trimesh.creation.box(extents=np.asarray(size)*.001)
        parts.append(block.apply_translation(np.asarray(center)*.001))
    angles = np.linspace(0,2*pi,25)
    for a,b in zip(angles,angles[1:]):
        shapes.hull([(r*cos(t),r*sin(t),z) for t in (a,b) for r in (12,23) for z in (6,31)])
    ring = trimesh.creation.annulus(r_min=.012,r_max=.023,height=.025,sections=96)
    parts.append(ring.apply_translation([0,0,.0185]))
    mesh = trimesh.util.concatenate(parts)
    return body,_triangles(mesh),[_visual(body,mesh,GRAPHITE,.25)]
