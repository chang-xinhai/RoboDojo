"""Check the different reference points for the Buzz task's named body and Newton force balance."""

from collections import deque
from importlib.util import find_spec
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from task.RoboDojo.tasks.buzz_wire_3d import buzz_wire_3d


def wand_task(com_velocity, angular_speed):
    # The release's wand COM is displaced along its local X axis. Turning the
    # body through 90 degrees also tests conversion of that offset to world axes.
    rotation = Rotation.from_euler("z", 90, degrees=True)
    task = buzz_wire_3d.__new__(buzz_wire_3d)
    task.wand_com_local = np.array([0.008148161694407463, 0.0, 0.0])
    origin = np.array([0.3, -0.2, 1.1])
    pose = np.r_[origin, rotation.as_quat()]
    velocity = np.r_[rotation.apply([0.0, com_velocity, 0.0]), [0.0, 0.0, angular_speed]]
    task.wand = SimpleNamespace(get_velocities=lambda: velocity[None], get_transforms=lambda: pose[None])
    task.tick = 1
    task.unknown = set()
    task.centers = np.zeros((1, 3))
    task.halfs = np.zeros((1, 3))
    task.rotations = Rotation.identity(1)
    task.robot = SimpleNamespace(collision_aabbs=lambda: (np.zeros((1, 3)), np.zeros((1, 3))))
    task.grasp = SimpleNamespace(manager=SimpleNamespace(hands={"arm": {"binding": None}}))
    return task


class BuzzWandVelocityTest(unittest.TestCase):
    def test_grader_uses_the_body_origin_on_both_sides_of_the_quiet_limit(self):
        for com_speed, angular_speed, expected_origin_speed, expected_quiet in [
            (0.00105, 0.015, 0.000927777574583888, True),
            (0.00095, -0.015, 0.001072222425416112, False),
            (0.00095, 0.0, 0.00095, True),
        ]:
            with self.subTest(com_speed=com_speed, angular_speed=angular_speed):
                task = wand_task(com_speed, angular_speed)
                state = task._state([], True)["bodies"]["wand"]
                np.testing.assert_allclose(state["linear_velocity_m_s"], [-expected_origin_speed, 0, 0], atol=1e-14)
                np.testing.assert_allclose(state["angular_velocity_rad_s"], [0, 0, angular_speed])
                np.testing.assert_allclose(task.wand_com_velocity(), [-com_speed, 0, 0], atol=1e-14)
                quiet = np.linalg.norm(state["linear_velocity_m_s"]) <= 0.001 and abs(angular_speed) <= 0.02
                self.assertEqual(quiet, expected_quiet)

    def test_weld_balance_uses_mass_center_acceleration_and_measured_contact_impulse(self):
        # USD authoring is unused by the production sample method. Load that
        # method in a private module so this numerical test runs without Kit.
        path = find_spec("task.RoboDojo.buzz_wire.grasp").origin
        authoring_api = SimpleNamespace(Gf=None, PhysxSchema=None, Usd=None, UsdGeom=None, UsdPhysics=None)
        with patch.dict(sys.modules, {"pxr": authoring_api}):
            backend_class = runpy.run_path(path)["GraspBackend"]
        task = wand_task(0.001, 0.025)
        task.mass = 0.03
        task.sub_dt = 0.001
        task.jaw_paths = {"left": "/jaw"}
        task.weld_wrench = lambda: np.array([2.0, 0, 0, 0, 0, 0])
        backend = backend_class.__new__(backend_class)
        backend.env = task
        backend.manager = SimpleNamespace(hands={"arm": {"binding": object()}})
        backend.prev_v = np.zeros(3)
        backend.force_window = deque(maxlen=1)
        backend.untouched = 0.0
        backend.slipped = False
        backend.slip_force = 65.0
        # A +Z contact supports the body against gravity. Its COM accelerates
        # at −1 m/s² along global X, leaving 0.03 N for the grasp reaction.
        weight = task.mass * 9.81
        backend.sample(
            [
                dict(
                    role_a="wand_handle",
                    role_b="robot",
                    shape_b="/jaw/pad",
                    touching=True,
                    impulse_ns=[0, 0, weight * task.sub_dt],
                    force_n=[0, 0, weight],
                )
            ]
        )
        self.assertAlmostEqual(backend.balance_force_n, 0.03, places=12)
        self.assertEqual(backend.mean_force_n, 2.0)
        np.testing.assert_allclose(backend.prev_v, [-0.001, 0, 0], atol=1e-14)


if __name__ == "__main__":
    unittest.main()
