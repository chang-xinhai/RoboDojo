"""Express the rigid finger's contact resultant in its optical pad axes."""

import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation


def read_pad_force(sensor, spec, num_envs):
    """Return (right shear, down shear, inward compression) in N for each environment."""
    data = sensor.data
    # Request friction explicitly so an older normal-only backend cannot pass silently.
    normal = data.net_normal_forces_w
    friction = data.net_friction_forces_w
    pose = data.quat_w
    if normal is None or friction is None or pose is None:
        raise RuntimeError("Fingertip forces require native normal/friction buffers and tracked pose.")
    shape = (num_envs, 1, 3)
    if tuple(normal.torch.shape) != shape or tuple(friction.torch.shape) != shape:
        raise ValueError(f"Expected one contact-reporting finger body per environment, shape {shape}")
    if tuple(pose.torch.shape) != (num_envs, 1, 4):
        raise ValueError("Expected one body-to-world XYZW quaternion per finger and environment")
    world = (normal.torch + friction.torch)[:, 0].detach().cpu().numpy()
    quat = pose.torch[:, 0].detach().cpu().numpy()
    if not np.isfinite(world).all() or not np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-3):
        raise ValueError("Invalid native contact force or finger orientation")
    body = Rotation.from_quat(quat).apply(world, inverse=True)
    outward = np.asarray(spec["normal"])
    right = np.asarray(spec["image_right"])
    down = np.cross(outward, right)
    return (body @ np.column_stack((right, down, -outward))).astype(np.float32)


CSV_COLUMNS = ("video_frame", "physics_step", "sim_time_s", "pad", "optical_contact",
               "normal_force_n", "shear_right_n", "shear_down_n", "force_source")


def frame_force_rows(tactile, frame_index):
    rows = []
    for pad, sample in tactile.items():
        if "normal_force_n" in sample:
            tx, ty = sample["shear_force_xy_n"]
            rows.append((frame_index, sample["force_physics_step"], sample["force_sim_time_s"], pad,
                         sample["contact"], sample["normal_force_n"], tx, ty, sample["force_source"]))
    return rows


def write_force_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, newline="", mode="w", encoding="utf-8") as out:
            temporary = Path(out.name)
            writer = csv.writer(out)
            writer.writerow(CSV_COLUMNS)
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
