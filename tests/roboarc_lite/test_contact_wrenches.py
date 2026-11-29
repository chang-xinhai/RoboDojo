from types import SimpleNamespace
import unittest

import numpy as np

from task.RoboDojo.roboarc_lite.core.contact_wrenches import ContactWrenchStream


class ContactWrenchTests(unittest.TestCase):
    def test_raw_patch_moment_and_reaction_share_one_world_origin(self):
        stream = ContactWrenchStream(SimpleNamespace(sub_dt=0.01), reference_world_m=(2.0, 0.0, 0.0))
        stream.begin()
        stream.headers.append(
            dict(
                actor_a="arm",
                actor_b="workpiece",
                normal_contacts=[dict(position_m=[3, 0, 0], impulse_ns=[0, 1, 0])],
                patch_friction_anchors=[
                    dict(position_m=[2, 1, 0], impulse_ns=[1, 0, 0]),
                    dict(position_m=[2, -1, 0], impulse_ns=[-1, 0, 0]),
                ],
            )
        )
        stream.finish(1, 0.01)
        for actor, sign in (("arm", 1), ("workpiece", -1)):
            sample = stream.latest["bodies"][actor]
            np.testing.assert_allclose(sample["impulse_ns"], [0, sign, 0])
            np.testing.assert_allclose(sample["angular_impulse_nms"], [0, 0, -sign])
            np.testing.assert_allclose(sample["mean_torque_nm"], [0, 0, -100 * sign])
        stream.reset()
        self.assertIsNone(stream.latest)
        stream.begin()
        stream.finish(1, 0.01)
        self.assertEqual(stream.latest["epoch"], 1)
        self.assertEqual(stream.latest["bodies"], {})
        self.assertEqual(stream.latest["contacts"], [])
