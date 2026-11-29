"""Recover the exact optical camera used in the upstream privileged video."""
import json
import math
import numpy as np
import mujoco


def camera_description(release):
    view = json.loads((release.package / "tests/video_view.json").read_text())
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = view["center"]
    cam.distance = 1.8 * float(view["scale"])
    fx, fy = view["front"]
    cam.azimuth = math.degrees(math.atan2(-fy, -fx)) + 25.
    cam.elevation = -35.
    model = release.model
    viewport = mujoco.MjvScene(model, maxgeom=max(10000, 2 * model.ngeom))
    mujoco.mjv_updateScene(model, release.source.data, mujoco.MjvOption(), None, cam,
                           mujoco.mjtCatBit.mjCAT_ALL, viewport)
    left, right = viewport.camera
    position = (left.pos + right.pos) * .5
    orientation = (left.forward + right.forward) * .5
    up = (left.up + right.up) * .5
    fovy = math.degrees(2 * math.atan((left.frustum_top - left.frustum_bottom) / (2 * left.frustum_near)))
    return {"assembly": {"position": position.tolist(), "target": (position + orientation).tolist(),
                         "up": up.tolist(), "fov_y_deg": fovy, "resolution": [512, 288],
                         "near": float(left.frustum_near), "far": float(left.frustum_far), "parent_path":None}}


def frame_grid(nrows, settle_rows, max_frames=750):
    """Exact reset, stride and final image emitted by published render_video.py."""
    total = nrows + settle_rows
    stride = max(1, math.ceil(total / max_frames))
    return [0, *range(stride, total + 1, stride), total]
