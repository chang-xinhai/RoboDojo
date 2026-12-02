"""Recreate IKEA 365+ beam placement measurements from the recorded world poses."""
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def world_poses(archive, name):
    data = archive[name]
    np.testing.assert_allclose(np.linalg.norm(data[:, 3:], axis=1), 1.0, atol=1e-6, rtol=0)
    return data[:, :3], Rotation.from_quat(data[:, [4, 5, 6, 3]])


def relative(host, part):
    pos, rot = host
    other_pos, other_rot = part
    inverse = rot.inv()
    return inverse.apply(other_pos - pos), inverse * other_rot


def compose(host, local):
    pos, rot = host
    other_pos, other_rot = local
    return pos + rot.apply(other_pos), rot * other_rot


def check():
    folder = Path(__file__).resolve().parent
    receipt = json.loads((folder / "measurements.json").read_text())
    path = folder / "member-poses.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["recorded_poses_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        assert str(archive["official_trajectory_sha256"]) == receipt["official_trajectory_sha256"]
        rows = archive["row"]
        assert np.array_equal(rows, np.arange(31500, 37978))
        anchor = int(np.flatnonzero(rows == 36977)[0])
        window = (rows >= 33977) & (rows <= 37977)
        seat = archive["seat_in_A_m"]
        names = ("native", "physx")
        left = {name: world_poses(archive, name + "_left_wrist") for name in names}
        a = {name: world_poses(archive, name + "_member_a") for name in names}
        b = {name: world_poses(archive, name + "_member_b") for name in names}
    half_turn = Rotation.from_rotvec([0, 0, np.pi])
    for at, ar, bt, br in product(names, repeat=4):
        rel_p, rel_r = relative((a[at][0], a[ar][1]), (b[bt][0], b[br][1]))
        offset = (rel_p - seat) * 1000
        lateral = np.linalg.norm(offset[:, :2], axis=1)
        angle = np.rad2deg(np.minimum(rel_r.magnitude(), (half_turn.inv() * rel_r).magnitude()))
        eligible = (np.abs(offset[:, 2]) < 0.1) & (lateral < 0.6) & (angle < 1.5)
        expected = receipt["component_exchange"]["/".join((at, ar, bt, br))]
        np.testing.assert_allclose(
            [offset[anchor, 2], lateral[anchor], angle[anchor]],
            [expected["axial_mm"], expected["lateral_mm"], expected["angle_deg"]],
            atol=1e-8, rtol=0,
        )
        assert np.count_nonzero(eligible & window) == expected["eligible_recorded_rows"]
    for label, wrist, grip in (
        ("measured", "physx", "physx"),
        ("wrist_only", "physx", "native"),
        ("body_in_wrist_only", "native", "physx"),
    ):
        body = compose(left[wrist], relative(left[grip], b[grip]))
        p, r = relative(b["native"], body)
        measured = [1000 * np.linalg.norm(p[anchor]), np.rad2deg(r[anchor].magnitude())]
        saved = receipt["wrist_exchange"][label]
        np.testing.assert_allclose(measured, [saved["position_mm"], saved["rotation_deg"]], atol=1e-8, rtol=0)
        print(f"{label:<20} {measured[0]:8.3f} mm  {measured[1]:7.3f} degrees")


if __name__ == "__main__":
    check()
