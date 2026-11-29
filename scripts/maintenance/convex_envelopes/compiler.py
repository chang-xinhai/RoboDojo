"""PhysX cooking and closed convex distance calculations used by the maintenance rebuild."""

import base64
from collections import deque
import zlib

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


def pack(array):
    return base64.b85encode(zlib.compress(np.ascontiguousarray(array).tobytes(), 9)).decode()


def bisect(points, axis):
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    cut = 0.5 * (vertices[:, axis].min() + vertices[:, axis].max())
    edges = np.unique(np.sort(hull.simplices[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    crossing = (a[:, axis] - cut) * (b[:, axis] - cut) < 0
    a, b = a[crossing], b[crossing]
    intersections = a + (b - a) * ((cut - a[:, axis]) / (b[:, axis] - a[:, axis]))[:, None]
    pieces = []
    for side in (vertices[:, axis] <= cut, vertices[:, axis] >= cut):
        clipped = np.unique(np.vstack((vertices[side], intersections)), axis=0)
        pieces.append(clipped[ConvexHull(clipped).vertices])
    return pieces


def directed_distance(vertices, other):
    """Maximum vertex distance to the closed opposite body, including face interiors and edges."""
    hull = ConvexHull(other)
    normal, offset = hull.equations[:, :3], hull.equations[:, 3]
    outside = vertices[(vertices @ normal.T + offset).max(axis=1) > 1.0e-10]
    a, b, c = other[hull.simplices].transpose(1, 0, 2)
    ab, ac = b - a, c - a

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    aa, az, zz = dot(ab, ab), dot(ab, ac), dot(ac, ac)
    divisor = aa * zz - az * az
    maximum = 0.0
    for vertex in outside:
        height = normal @ vertex + offset
        relative = vertex - height[:, None] * normal - a
        d1, d2 = dot(relative, ab), dot(relative, ac)
        valid = divisor != 0
        u = np.divide(zz * d1 - az * d2, divisor, out=np.zeros_like(d1), where=valid)
        v = np.divide(aa * d2 - az * d1, divisor, out=np.zeros_like(d2), where=valid)
        inside = valid & (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1.0 + 1e-10)
        best = np.min(np.abs(height[inside]), initial=np.inf)
        for start, end in ((a, b), (a, c), (b, c)):
            edge = end - start
            frac = np.clip(dot(vertex - start, edge) / dot(edge, edge), 0.0, 1.0)
            best = min(best, np.linalg.norm(vertex - start - frac[:, None] * edge, axis=1).min())
        maximum = max(maximum, best)
    return maximum


def solid_bound_mm(a, b):
    # A point of either vertex set is also a point of its solid. The inexpensive
    # symmetric point-set bound is sufficient when only floating-point noise remains.
    near = max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) * 1000
    if near < 1.0e-4:
        return near
    return 1000 * max(directed_distance(a, b), directed_distance(b, a))


def normalize(points):
    center = (points.max(axis=0) + points.min(axis=0)) * 0.5
    gain = np.exp2(np.ceil(np.log2(0.5 / np.ptp(points, axis=0))))
    return center, gain, ((points - center) * gain).astype("<f4")


def cook(stage, points, counter):
    from omni.physx import get_physx_cooking_interface
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils, Vt

    path = f"/World/Probe{next(counter)}"
    center, gain, vertices = normalize(points)
    faces = ConvexHull(points).simplices
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    mesh.AddScaleOp().Set(Gf.Vec3f(*map(float, 1.0 / gain)))
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    config = PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim)
    config.CreateHullVertexLimitAttr(255)
    config.CreateMinThicknessAttr(0.001)
    result = []

    def readback(status, hulls):
        if not hulls or not str(status).endswith("RESULT_VALID"):
            raise RuntimeError(f"The PhysX cooker rejected {path}: {status}")
        result.extend([[v.x, v.y, v.z] for hull in hulls for v in hull.vertices])

    get_physx_cooking_interface().request_convex_collision_representation(
        stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt(),
        collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
        run_asynchronously=False,
        on_result=readback,
    )
    return np.asarray(result) / gain + center


def compile_cloud(points, unit, conversion_error_mm, cook_cell):
    pending = deque([("", points)])
    cells, bounds = [], []
    while pending:
        tag, values = pending.popleft()
        delta = solid_bound_mm(values, cook_cell(values))
        if delta + conversion_error_mm > 0.085:
            span = np.ptp(values, axis=0)
            axes = np.sort(span)
            radial = not tag and len(values) in (64, 128) and axes[2] > 3 * axes[1] and axes[1] < 1.1 * axes[0]
            axis = int(np.argmin(span) if radial else np.argmax(span))
            halves = bisect(values, axis)
            pending.extend(((tag + "0", halves[0]), (tag + "1", halves[1])))
            continue
        bounds.append(delta)
        if not tag:
            continue
        hull = ConvexHull(values)
        faces = hull.simplices.copy()
        a, b, c = values[faces].transpose(1, 0, 2)
        invert = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
        faces[invert] = faces[invert, ::-1]
        center, gain, vertices = normalize(values)
        cells.append(
            dict(
                center=(center / unit).tolist(),
                scale=(1.0 / (gain * unit)).tolist(),
                points=pack(vertices),
                faces=pack(faces.astype("<i4")),
            )
        )
    return cells, max(bounds) + conversion_error_mm
