"""CPU component checks. Backend buffers, optical camera and renderer are fixtures."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from env.camera_manager.capture.fingertip_force import frame_force_rows, read_pad_force, write_force_csv
from env.camera_manager.capture.tactile_capture import TactileCapture


def buffer(array):
    return Obj(torch=torch.as_tensor(np.asarray(array), dtype=torch.float32))


def raw_sensor(normal, friction, quats):
    return Obj(data=Obj(net_normal_forces_w=buffer(normal), net_friction_forces_w=buffer(friction),
                        quat_w=buffer(quats)))


class FingerForceTests(unittest.TestCase):
    def setUp(self):
        self.mounts = TactileCapture._mounts("x5")
        self.identity = [[[0, 0, 0, 1]]]

    def test_mirrored_fingers_both_shear_axes_and_sign(self):
        for spec, sign in zip(self.mounts, (1, -1)):
            for a in (1, -1):
                sensor = raw_sensor([[[0, 3*sign, 0]]], [[[-a, 0, 2*a*sign]]], self.identity)
                result = read_pad_force(sensor, spec, 1)
                np.testing.assert_allclose(result, [[2*a, a, 3]])

    def test_world_rotation_and_env_isolation(self):
        rot = Rotation.from_euler("xyz", [45, -32, 125], degrees=True)
        n = rot.apply([0, 4, 0])
        t = rot.apply([1, 0, -2])
        src = raw_sensor([[n], [[0, 0, 0]]], [[t], [[0, 0, 0]]],
                         [[rot.as_quat()], [[0, 0, 0, 1]]])
        f = read_pad_force(src, self.mounts[0], 2)
        np.testing.assert_allclose(f, [[-2, -1, 4], [0, 0, 0]], atol=1e-5)

    def test_oblique_contact_and_tensile_sign(self):
        # Even with zero friction an oblique normal reaction projects into a pad shear axis.
        sensor = raw_sensor([[[2, -1, 0]]], [[[0, 0, 0]]], self.identity)
        np.testing.assert_allclose(read_pad_force(sensor, self.mounts[0], 1), [[0, -2, -1]])

    def test_missing_invalid_buffers(self):
        s = raw_sensor([[[0, 0, 0]]], [[[0, 0, 0]]], self.identity)
        s.data.net_friction_forces_w = None
        with self.assertRaises(RuntimeError):
            read_pad_force(s, self.mounts[0], 1)
        for bad in (float("nan"), 0.4):
            s = raw_sensor([[[0, 0, 0]]], [[[0, 0, 0]]], [[[0, 0, 0, bad]]])
            with self.assertRaises(ValueError):
                read_pad_force(s, self.mounts[0], 1)

    def make_capture(self, enabled):
        cap = TactileCapture({"force_enabled": enabled}, Obj(num_envs=1, device="cpu"))
        cap._clock = Obj(get_physics_step_count=lambda: 25, get_physics_dt=lambda: 0.004)
        depth = torch.full((1, 4, 3, 1), 0.0106, dtype=torch.float32)
        camera = Obj(update=lambda *a, **k: None, data=Obj(output={"distance_to_image_plane": Obj(torch=depth)}))
        cap._renderer = Obj(render=lambda h: torch.zeros((*h.shape, 3), dtype=torch.uint8))
        for side in ("left", "right"):
            for i, spec in enumerate(self.mounts):
                name = f"{side}_finger_{i}"
                cap.cameras[name] = camera
                cap.pad_specs[name] = dict(spec, nominal_depth_m=0.0106)
                if enabled:
                    sign = 1 if i == 0 else -1
                    cap.force_sensors[name] = raw_sensor([[[0, 3*sign, 0]]], [[[0, 0, 0]]], self.identity)
        return cap

    def test_capture_to_obs_to_csv(self):
        cap = self.make_capture(True)
        cap.capture()
        obs = cap.observation(0)
        self.assertEqual(len(obs), 4)
        for sample in obs.values():
            self.assertFalse(sample["contact"])
            self.assertEqual(sample["normal_force_n"], 3.0)
            self.assertEqual(sample["force_physics_step"], 25)
            self.assertAlmostEqual(sample["force_sim_time_s"], 0.1)
            sample["shear_force_xy_n"][:] = -9
        rows = frame_force_rows(cap.observation(0), 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "force.csv"
            write_force_csv(path, rows)
            with path.open(newline="") as f:
                records = list(csv.DictReader(f))
            self.assertEqual({r["pad"] for r in records}, set(obs))
            self.assertTrue(all(float(r["shear_right_n"]) == 0 for r in records))
            self.assertTrue(all(r["video_frame"] == "1" for r in records))
        cap.reset()
        with self.assertRaises(RuntimeError):
            cap.observation(0)
        cap.destroy()
        self.assertFalse(cap.force_sensors)

    def test_optical_only(self):
        cap = self.make_capture(False)
        cap.capture()
        obs = cap.observation(0)
        self.assertEqual(frame_force_rows(obs, 0), [])
        self.assertTrue(all(set(sample) == {"rgb", "indentation", "contact"} for sample in obs.values()))

    def test_physics_advanced_during_capture(self):
        cap = self.make_capture(True)
        steps = iter((10, 11))
        cap._clock.get_physics_step_count = lambda: next(steps)
        with self.assertRaisesRegex(RuntimeError, "Physics advanced"):
            cap.capture()


if __name__ == "__main__":
    unittest.main()
