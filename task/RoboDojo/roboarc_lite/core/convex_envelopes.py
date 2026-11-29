"""Install verified PhysX convex cells while retaining each released visual mesh and logical shape."""
import base64
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

_COLLISION_APIS = (
    UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI, PhysxSchema.PhysxCollisionAPI,
    PhysxSchema.PhysxConvexHullCollisionAPI, UsdPhysics.FilteredPairsAPI,
)
_PHYSICS_PREFIXES = ("physics:", "physxCollision:", "physxConvexHullCollision:", "material:binding:physics")


@lru_cache(maxsize=1)
def _index():
    path = Path(__file__).with_name("convex_envelope_index.json")
    records = json.loads(path.read_text())
    return records, {key.split("_", 1)[0] for key in records}


@lru_cache(maxsize=1)
def _cell_data():
    return json.loads(Path(__file__).with_name("convex_envelope_cells.json").read_text())


def _decode(s, dtype):
    return np.frombuffer(zlib.decompress(base64.b85decode(s)), dtype=dtype).reshape(-1, 3)


def _single_mesh(parent, points):
    # Normalize the raw coordinates. Its inverse USD scale leaves each world vertex fixed.
    center = (np.max(points, axis=0) + np.min(points, axis=0)) * 0.5
    gain = np.exp2(np.ceil(np.log2(0.5 / np.ptp(points, axis=0))))
    vertices = np.ascontiguousarray((points - center) * gain, dtype=np.float32)
    return [(center, 1.0 / gain, vertices, parent.GetFaceVertexCountsAttr().Get(),
             parent.GetFaceVertexIndicesAttr().Get())]


def _prepared_meshes(key):
    cells = []
    for record in _cell_data()[key]:
        vertices = _decode(record["points"], "<f4")
        faces = _decode(record["faces"], "<i4")
        cells.append((record["center"], record["scale"], vertices,
                      Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)),
                      Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel()))))
    return cells


def _replace(stage, parent, cells):
    old = parent.GetPrim()
    old_path = old.GetPath()
    layer = stage.GetEditTarget().GetLayer()
    paths = []
    props = [p for p in old.GetAuthoredProperties() if p.GetName().startswith(_PHYSICS_PREFIXES)]
    schemas = [schema for schema in _COLLISION_APIS if old.HasAPI(schema)]
    for i, (center, scale, vertices, counts, faces) in enumerate(cells):
        path = old_path.AppendChild(f"collisionCell{i}")
        mesh = UsdGeom.Mesh.Define(stage, path)
        prim = mesh.GetPrim()
        for schema in schemas:
            schema.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim)
        for prop in props:
            if not Sdf.CopySpec(layer, prop.GetPath(), layer, path.AppendProperty(prop.GetName())):
                raise RuntimeError(f"Could not preserve {prop.GetPath()} on {path}")
        hull = PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim)
        hull.CreateHullVertexLimitAttr(255)
        hull.CreateMinThicknessAttr(0.001)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        mesh.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
        mesh.MakeInvisible()
        paths.append(str(path))
    # The unchanged visual stays at the original path. Runtime pose edits therefore
    # still move every physics cell through the original transform hierarchy.
    for schema in schemas:
        old.RemoveAPI(schema)
    for prop in props:
        if prop.GetName().startswith(("physics:", "physxCollision:", "physxConvexHullCollision:")):
            old.RemoveProperty(prop.GetName())
    return tuple(paths)


def install_shapes(stage, paths):
    """Expand only prequalified mesh-content hashes; return original path to actual cell paths."""
    table, known_meshes = _index()
    cache = UsdGeom.XformCache()
    moved = {}
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype="<f4")
        digest = hashlib.sha256(points.tobytes()).hexdigest()
        if digest not in known_meshes:
            continue
        transform = np.asarray(cache.GetLocalToWorldTransform(prim))
        lengths = np.linalg.norm(transform[:3, :3], axis=1)
        powers = np.rint(np.log2(lengths)).astype(int)
        if not np.allclose(lengths, np.exp2(powers), rtol=1e-5, atol=1e-12):
            continue
        key = digest + "_" + ",".join(map(str, powers))
        count = table.get(key)
        if count is None:
            continue
        cells = _single_mesh(mesh, points.astype(float)) if count == 1 else _prepared_meshes(key)
        moved[path] = _replace(stage, mesh, cells)
    if moved:
        # A conditional material route or geometry exclusion may reference either
        # endpoint. Expand all incoming/outgoing relationships after both were split.
        for prim in stage.Traverse():
            for key in ("physics:filteredPairs", "collection:colliders:includes"):
                rel = prim.GetRelationship(key)
                if not rel:
                    continue
                targets = rel.GetTargets()
                if any(str(t) in moved for t in targets):
                    rel.SetTargets([Sdf.Path(p) for t in targets for p in moved.get(str(t), (str(t),))])
    return moved


def install(author):
    """Preserve MJCF IDs, material-conditional aliases and mask updates for all physical cells."""
    paths = author.shape_ids
    moved = install_shapes(author.stage, tuple(paths))
    if not moved:
        return
    by_geom = {}
    for original, cells in moved.items():
        gid = paths.pop(original)
        by_geom.setdefault(gid, []).extend(cells)
        for path in cells:
            paths[path] = gid
    for g in by_geom:
        author.shape_parts[g] = tuple(path for path, gid in paths.items() if gid == g)
    for key, targets in list(author.live_masks.initial_pair_targets.items()):
        new_targets = {p for t in targets for p in moved.get(t, (t,))}
        for path in moved.get(key, (key,)):
            author.live_masks.initial_pair_targets[path] = new_targets.copy()
