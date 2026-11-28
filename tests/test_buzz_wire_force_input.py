import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from src.buzz_wire_capture.force_grid import PadForceGrid


class BuzzWireForceTests(unittest.TestCase):
    def setUp(self):
        pose = np.array([[[0., 0., 0., 0., 0., 0., 1.]]])
        self.pose = pose
        link = SimpleNamespace(shared_metatype=SimpleNamespace(link_names=["jaw"]),
                               get_link_transforms=lambda: pose)
        self.mount = dict(parent_path="/jaw", center=[0, 0, 0], normal=[0, -1, 0],
                          image_right=[1, 0, 0], width_m=.02, height_m=.03)
        self.grid = PadForceGrid(SimpleNamespace(robot=SimpleNamespace(view=link), sub_dt=.01),
                                 {"left": self.mount})

    def sample(self, force, swap=False, position=(0, 0, 0)):
        a, b = ("/rig/probe", "/jaw/pad") if swap else ("/jaw/pad", "/rig/probe")
        self.grid.sample([dict(shape_a=a, shape_b=b, role_a="a", role_b="b", force_n=force,
                               touching=True, position_m=position)])

    def test_signed_force_is_independent_of_pair_order_and_wrist_rotation(self):
        rot = Rotation.from_euler("xyz", [15, 40, 75], degrees=True)
        self.pose[0, 0, 3:] = rot.as_quat()
        self.assertFalse(self.grid.control_observation(0.)["left"]["force_valid"])
        for i, swapped in enumerate((False, True)):
            force = rot.apply([2, 3, -4]) * (-1 if swapped else 1)
            self.sample(force, swap=swapped)
            pad = self.grid.control_observation((i+1)*.01)["left"]
            np.testing.assert_allclose([pad["normal_force_n"], *pad["shear_force_xy_n"]], [3, 2, -4])
            self.assertTrue(pad["force_valid"])

    def test_camera_and_control_windows_do_not_consume_each_other(self):
        self.sample([2, 3, -4])
        first = self.grid.control_observation(.01)["left"]
        self.sample([-2, 3, 4])
        images, meta = {"tactile/left": {}}, {"tactile_left": {}}
        self.grid.observation(.02, images, meta)
        group = images["tactile/left"]
        self.assertAlmostEqual(group["taxel_normal_force_n"].sum(), 3)
        self.assertAlmostEqual(group["taxel_shear_magnitude_n"].sum(), np.sqrt(20), places=5)
        self.assertEqual(group["taxel_contact_count"].sum(), 2)
        second = self.grid.control_observation(.02)["left"]
        np.testing.assert_allclose(second["shear_force_xy_n"], [-2, 4])
        self.assertEqual(first["shear_force_xy_n"], [2, -4])
        self.assertEqual(second["force_window_start_s"], .01)
        self.sample([3, 4, 5], position=(.05, 0, 0))
        idle = self.grid.control_observation(.03)["left"]
        self.assertTrue(idle["force_valid"])
        self.assertEqual([idle["normal_force_n"], *idle["shear_force_xy_n"]], [0., 0., 0.])

    def test_opposite_shear_cancels_and_quiet_substeps_are_averaged(self):
        self.sample([2, 3, 0])
        self.sample([-2, 3, 0])
        pad = self.grid.control_observation(.04)["left"]
        self.assertEqual(pad["shear_force_xy_n"], [0., 0.])
        self.assertAlmostEqual(pad["normal_force_n"], 1.5)


if __name__ == "__main__":
    unittest.main()
