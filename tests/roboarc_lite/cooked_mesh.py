"""Check live PhysX convex cells against a closed source mesh at a measured configuration."""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


def check_cooked_mesh(engine, geom_name, qpos, *, paths=None):
    import mujoco
    from omni.physx import get_physx_cooking_interface
    from pxr import PhysicsSchemaTools, UsdGeom, UsdUtils

    model = engine.model
    geom = model.geom(geom_name).id
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]].astype(float)
    home = mujoco.MjData(model)
    home.qpos[:] = qpos
    mujoco.mj_kinematics(model, home)
    rotation = home.geom_xmat[geom].reshape(3, 3)
    reference = ConvexHull(vertices)

    stage = engine.stage
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    transforms = UsdGeom.XformCache()
    cells = []
    if paths is None:
        paths = engine.author.collider_paths(geom)
    for path in paths:
        matrix = np.asarray(transforms.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))

        def read_hulls(status, shapes):
            if not str(status).endswith("RESULT_VALID") or not shapes:
                raise AssertionError(f"PhysX returned no convex shapes for {path}: {status}")
            for shape in shapes:
                points = np.array([(v.x, v.y, v.z) for v in shape.vertices])
                world = points @ matrix[:3, :3] + matrix[3, :3]
                cells.append(ConvexHull((world - home.geom_xpos[geom]) @ rotation))

        get_physx_cooking_interface().request_convex_collision_representation(
            stage_id=stage_id,
            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),
            run_asynchronously=False,
            on_result=read_hulls,
        )
    if not cells:
        raise AssertionError(f"{geom_name} has no registered convex collider")

    def outside(points, hull):
        return (points @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1)

    # Compare the two surfaces in both directions. A few micrometres can
    # reverse the contact sign between a screw and its guide.
    tolerance = 1e-6
    expansion = max(outside(c.points[c.vertices], reference).max() for c in cells)
    omissions = np.min([outside(vertices[reference.vertices], c) for c in cells], axis=0)
    if expansion > tolerance or omissions.max() > tolerance:
        raise AssertionError(f"{geom_name} face residuals in metres: outside {expansion}, missing {omissions.max()}")
    np.testing.assert_allclose(sum(c.volume for c in cells), reference.volume, rtol=2e-5, atol=0)
    for left, right in combinations(cells, 2):
        # The largest sphere inside both cells detects duplicate physical volume.
        planes = np.vstack((left.equations, right.equations))
        intersection = linprog(
            [0, 0, 0, -1],
            A_ub=np.column_stack((planes[:, :3], np.ones(len(planes)))),
            b_ub=-planes[:, 3],
            bounds=[(None, None)] * 4,
        )
        if not intersection.success or intersection.x[3] > tolerance:
            raise AssertionError(f"{geom_name} colliders have overlapping interiors")
