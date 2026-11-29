"""Preserve the released VX300s finger housings during PhysX convex cooking."""

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, Vt
from scipy.spatial import ConvexHull

FINGER_MESHES = {
    prefix + "vx300s_8_custom_finger_" + side for prefix in ("", "vx_") for side in ("left", "right")
}


def _bisect(points, axis=None):
    """Intersect a closed convex polyhedron with two half-spaces, by default along its longest axis."""
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    if axis is None:
        axis = int(np.argmax(np.ptp(vertices, axis=0)))
    boundary = (vertices[:, axis].max() + vertices[:, axis].min()) * 0.5
    edges = hull.simplices[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    start, end = points[edges[:, 0]], points[edges[:, 1]]
    crossing = (start[:, axis] - boundary) * (end[:, axis] - boundary) < 0
    start, end = start[crossing], end[crossing]
    fraction = (boundary - start[:, axis]) / (end[:, axis] - start[:, axis])
    cuts = start + (end - start) * fraction[:, None]
    parts = []
    for mask in (vertices[:, axis] <= boundary, vertices[:, axis] >= boundary):
        clipped = np.unique(np.concatenate((vertices[mask], cuts)), axis=0)
        parts.append(clipped[ConvexHull(clipped).vertices])
    return parts


def _write_cell(mesh, points):
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward, ::-1]
    center = (points.max(axis=0) + points.min(axis=0)) * 0.5
    scale = np.exp2(np.ceil(np.log2(0.5 / np.ptp(points, axis=0))))
    local_points = np.ascontiguousarray((points - center) * scale, dtype=np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local_points))
    mesh.GetFaceVertexCountsAttr().Set([3] * len(faces))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel(), dtype=np.int32)))
    mesh.AddTranslateOp(opSuffix="hullCenter").Set(Gf.Vec3d(*map(float, center)))
    # A conditioned source mesh already has an outer scale. Keep both transforms in order.
    suffix = "cellCondition" if mesh.GetPrim().HasAttribute("xformOp:scale") else ""
    mesh.AddScaleOp(opSuffix=suffix).Set(Gf.Vec3f(*map(float, 1.0 / scale)))


def install_cells(author, geom, cells, *, suffix, preserve_visual=False):
    """Bind disjoint collision cells to one source geometry before constructing any physics filters."""
    stage = author.stage
    layer = stage.GetEditTarget().GetLayer()
    original = Sdf.Path(author.shapes[geom])
    paths = []
    for number in range(len(cells)):
        if number == 0 and not preserve_visual:
            path = original
        else:
            path = original.ReplaceName(f"{original.name}_{suffix}{number}")
            if not Sdf.CopySpec(layer, original, layer, path):
                raise RuntimeError(f"Could not copy source collider {original}")
        paths.append(str(path))
        author.shape_ids[str(path)] = geom
    if preserve_visual:
        # RTX materials are attached to the original, complete source mesh by path.
        # Keep its render geometry and transfer all physics roles to the hidden cells.
        prim = stage.GetPrimAtPath(original)
        for schema in (UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI, PhysxSchema.PhysxCollisionAPI,
                       PhysxSchema.PhysxConvexHullCollisionAPI, UsdPhysics.FilteredPairsAPI):
            if prim.HasAPI(schema):
                prim.RemoveAPI(schema)
        del author.shape_ids[str(original)]
        author.shapes[geom] = paths[0]
    author.shape_parts[geom] = tuple(paths)
    for path, cell in zip(paths, cells):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        if preserve_visual:
            mesh.MakeInvisible()
        _write_cell(mesh, cell)


def preserve_finger_hulls(author, *, preserve_visual=False):
    """Three interior-disjoint cells reproduce the verified left/right release envelopes."""
    m, stage = author.m, author.stage
    for g, path in author.shapes.items():
        mesh_id = int(m.geom_dataid[g])
        if int(m.geom_type[g]) != 7 or m.mesh(mesh_id).name not in FINGER_MESHES:
            continue
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        lower, upper = _bisect(points)
        # The widest lobe needs a second cut on the lower side.
        lower_cells = _bisect(lower)
        if m.mesh(mesh_id).name.startswith("vx_"):
            # SVALLET releases the same STL with 346–348 convex vertices. Both
            # lower cells need one more cut to reproduce its finer surface.
            lower_cells = [part for cell in lower_cells for part in _bisect(cell)]
        install_cells(author, g, (upper, *lower_cells), suffix="fingerHull", preserve_visual=preserve_visual)
