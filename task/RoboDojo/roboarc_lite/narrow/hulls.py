"""Preserve the source convex collision envelopes of the released narrow-passage puzzle pieces."""

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, Vt
from scipy.spatial import ConvexHull


def _outward_faces(points):
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward, ::-1]
    return faces


def _write(mesh, points, center_cells):
    # PhysX applies its dimensional cooking tolerances in local mesh coordinates.
    if center_cells:
        center = 0.5 * (points.min(axis=0) + points.max(axis=0))
        points = points - center
        mesh.AddTranslateOp(opSuffix="cell").Set(Gf.Vec3d(*center.tolist()))
        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim()).CreateMinThicknessAttr(0.001)
    span = (0.5 if center_cells else 1.0) / np.ptp(points, axis=0)
    scale = np.exp2(np.ceil(np.log2(span)))
    faces = _outward_faces(points)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points * scale, dtype=np.float32)))
    mesh.GetFaceVertexCountsAttr().Set([3] * len(faces))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), dtype=np.int32)))
    mesh.AddScaleOp().Set(Gf.Vec3f(*(1.0 / scale).tolist()))
    return scale.tolist()


def _radial_parts(points):
    # The compiled key and three rotor spindles are exact polygonal prisms.
    # A fan of disjoint prisms covers all original facets, with shared internal faces.
    lower = points[points[:, 2] < 0].copy()
    upper = points[points[:, 2] >= 0].copy()
    if len(lower) != len(upper) or len(lower) not in (32, 64):
        raise ValueError("Expected two rings of the released key or lock spindle")
    rings = []
    for ring in (lower, upper):
        center = ring.mean(axis=0, dtype=np.float64)
        theta = np.arctan2(ring[:, 1] - center[1], ring[:, 0] - center[0])
        # Align the two rings at the same positive-X ray, including float32 noise.
        order = np.argsort(np.mod(theta + np.pi / len(ring), 2 * np.pi))
        rings.append(ring[order])
    if not np.allclose(rings[0][:, :2], rings[1][:, :2], atol=2e-7, rtol=0):
        raise ValueError("The released lock spindle has nonmatching extrusion rings")
    n = len(lower)
    parts = []
    for start in range(0, n, 16):
        ids = np.arange(start, start + 17) % n
        vertices = np.concatenate([ring[ids] for ring in rings])
        if n > 32:
            vertices = np.vstack([vertices, *(ring.mean(axis=0, dtype=np.float64) for ring in rings)])
        parts.append(vertices.astype(np.float32))
    return parts


def _bisect(points):
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    axis = int(np.argmax(np.ptp(vertices, axis=0)))
    offset = 0.5 * (vertices[:, axis].min() + vertices[:, axis].max())
    triangles = hull.simplices[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.unique(np.sort(triangles, axis=1), axis=0)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    cut = (a[:, axis] - offset) * (b[:, axis] - offset) < 0
    a, b = a[cut], b[cut]
    intersections = a + (b - a) * ((offset - a[:, axis]) / (b[:, axis] - a[:, axis]))[:, None]
    halves = []
    for keep in (vertices[:, axis] <= offset, vertices[:, axis] >= offset):
        cell = np.unique(np.vstack([vertices[keep], intersections]), axis=0)
        halves.append(cell[ConvexHull(cell).vertices])
    return halves


def _adaptive_parts(points, ranges):
    split = {node for first, last in ranges for node in range(first, last + 1)}
    pending = [(1, points.astype(float))]
    leaves = []
    while pending:
        node, points = pending.pop()
        if node in split:
            lo, hi = _bisect(points)
            pending.extend([(2 * node + 1, hi), (2 * node, lo)])
        else:
            leaves.append(points)
    return leaves


def preserve_task_hulls(env):
    from .partitions import SPLIT_NODES

    stage, author, model = env.stage, env.author, env.model
    layer = stage.GetEditTarget().GetLayer()
    aliases = {}
    records = []
    for path, gid in list(author.shape_ids.items()):
        if model.geom_type[gid] != 7:
            continue
        body = model.body(model.geom_bodyid[gid]).name
        name = model.mesh(model.geom_dataid[gid]).name
        clip = name in SPLIT_NODES
        if not clip and not body.startswith(("lock_key::", "lock_disc_", "lock_goal::")):
            continue
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        if clip:
            parts = _adaptive_parts(points, SPLIT_NODES[name])
        elif len(points) in (64, 128):
            parts = _radial_parts(points)
        elif len(points) == 8 and np.ptp(points, axis=0).max() / np.ptp(points, axis=0).min() >= 10:
            parts = [points]
        else:
            continue
        paths = [path]
        for index in range(1, len(parts)):
            alias = f"{path}_sector{index}"
            if not Sdf.CopySpec(layer, Sdf.Path(path), layer, Sdf.Path(alias)):
                raise RuntimeError(f"Failed to copy narrow-passage collider {path}")
            author.shape_ids[alias] = gid
            paths.append(alias)
        scales = [_write(UsdGeom.Mesh(stage.GetPrimAtPath(p)), v, clip) for p, v in zip(paths, parts)]
        records.append(
            dict(
                source_geom=gid,
                source_mesh=model.mesh(model.geom_dataid[gid]).name,
                source_vertices=len(points),
                paths=paths,
                local_scale=scales,
            )
        )
        if len(paths) > 1:
            aliases[path] = paths[1:]
    # Preserve incoming collision exclusions and the source mask group's membership
    # for every sector. Outgoing exclusions and material bindings were copied above.
    for prim in stage.Traverse():
        for rel in prim.GetRelationships():
            if rel.GetName() not in ("collection:colliders:includes", "physics:filteredPairs"):
                continue
            targets = list(rel.GetTargets())
            extra = [Sdf.Path(p) for t in targets for p in aliases.get(str(t), ())]
            if extra:
                rel.SetTargets(targets + extra)
    # Live mask updates must cover every physical path, including the specially
    # paired Robotiq materials. In a release scene all partners have static masks.
    grouped = {}
    for path, gid in author.shape_ids.items():
        grouped.setdefault(gid, []).append(path)
    for gid, paths in grouped.items():
        if len(paths) > 1:
            author.shape_parts[gid] = tuple(paths)
    return records


def use_cast_cage_surfaces(env):
    """Use the original outward faces of the world-fixed cage in PhysX narrow phase."""
    model, author = env.model, env.author
    cage = int(model.body("hedgehog_cage::cage").id)
    if author.owner[cage] in author.rigid:
        raise ValueError("The release cast cage must be world-fixed")
    count = 0
    for path, geom in author.shape_ids.items():
        if int(model.geom_bodyid[geom]) != cage:
            continue
        prim = env.stage.GetPrimAtPath(path)
        if not prim.IsA(UsdGeom.Mesh) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        faces = _outward_faces(points)
        mesh.GetFaceVertexCountsAttr().Set([3] * len(faces))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), dtype=np.int32)))
        UsdPhysics.MeshCollisionAPI.Apply(prim).GetApproximationAttr().Set("none")
        count += 1
    if not count:
        raise ValueError("The cast cage has no physical meshes")
    return count
