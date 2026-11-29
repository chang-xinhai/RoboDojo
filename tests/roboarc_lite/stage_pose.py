"""Check public USD body transforms against their live PhysX poses at the current clock."""

import numpy as np


def check_stage_pose(engine):
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation

    transforms = UsdGeom.XformCache()
    # Compare the origin and three points 10 cm along the actor axes. This
    # catches translation and rotation while using metres for every residual.
    points = np.vstack((np.zeros(3), 0.1 * np.eye(3)))
    for body in engine.author.rigid:
        path = engine.author.paths[body]
        pose = engine._view(body).get_transforms()[0]
        expected = Rotation.from_quat(pose[3:]).apply(points) + pose[:3]
        matrix = np.asarray(transforms.GetLocalToWorldTransform(engine.stage.GetPrimAtPath(path)))
        actual = points @ matrix[:3, :3] + matrix[3, :3]
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0, err_msg=str(path))
