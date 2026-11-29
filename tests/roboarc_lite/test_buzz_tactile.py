from types import SimpleNamespace
import unittest

import numpy as np

from src.buzz_wire_capture.force_grid import PadForceGrid


class PadForceGridTest(unittest.TestCase):
    def test_friction_anchor_has_its_own_taxel_and_moment_on_actor_b(self):
        view = SimpleNamespace(
            shared_metatype=SimpleNamespace(link_names=["finger"]),
            get_link_transforms=lambda: np.array([[[0, 0, 0, 0, 0, 0, 1]]]),
        )
        mount = dict(
            parent_path="/robot/finger",
            center=[0, 0, 0],
            normal=[0, 0, 1],
            image_right=[1, 0, 0],
            width_m=0.024,
            height_m=0.040,
        )
        for method in ("sdk_anchor_v2", "nearest_point_v1"):
            with self.subTest(method=method):
                grid = PadForceGrid(
                    SimpleNamespace(robot=SimpleNamespace(view=view), sub_dt=0.001), {"left": mount}, method
                )
                event = dict(
                    shape_a="/part/face",
                    role_a="part",
                    shape_b="/robot/finger/sphere",
                    role_b="finger",
                    touching=True,
                    position_m=[-0.0005, 0, 0],
                    impulse_ns=[0, 0, -0.004],
                    force_n=[0, -3, -4],
                    patch_friction_anchors=[dict(position_m=[0.0005, 0, 0], impulse_ns=[0, -0.003, 0])],
                )
                grid.sample([event])
                images, meta = {"tactile/left": {}}, {"tactile_left": {}}
                grid.observation(0.001, images, meta)
                frame = images["tactile/left"]
                self.assertEqual(frame["taxel_normal_force_n"][20, 11], 4)
                self.assertEqual(frame["taxel_contact_count"].sum(), 1)
                if method == "sdk_anchor_v2":
                    self.assertEqual(frame["taxel_shear_magnitude_n"][20, 12], 3)
                    self.assertEqual(frame["taxel_friction_anchor_count"][20, 12], 1)
                    wrench = meta["tactile_left"]["force_window"]["signed_by_window"]["inside"]["friction_anchors"]
                    np.testing.assert_allclose(wrench["impulse_ns"], [0, 0.003, 0])
                    np.testing.assert_allclose(wrench["angular_impulse_nms"], [0, 0, 1.5e-6])
                else:
                    self.assertEqual(frame["taxel_shear_magnitude_n"][20, 11], 3)
                grid.observation(0.002, images, meta)
                for channel in frame.values():
                    self.assertEqual(channel.sum(), 0)
