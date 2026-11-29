import unittest

import mujoco

from task.RoboDojo.roboarc_lite.core.angular_friction import AngularFriction
from task.RoboDojo.roboarc_lite.core.contact_window import SourceContactWindow


class ContactWindowTest(unittest.TestCase):
    def check(self, geom_margins, geom_gaps, pair_xml, option_xml, separations):
        m = mujoco.MjModel.from_xml_string(f"""<mujoco>
        {option_xml}<default><geom condim="4"/><pair condim="4"/></default>
        <worldbody><geom name="a" size=".1" margin="{geom_margins[0]}" gap="{geom_gaps[0]}"/>
        <body><freejoint/><geom name="b" size=".1" margin="{geom_margins[1]}" gap="{geom_gaps[1]}"/></body>
        </worldbody>{pair_xml}</mujoco>""")
        d = mujoco.MjData(m)
        window = SourceContactWindow(m)
        angular = AngularFriction.__new__(AngularFriction)
        angular.model, angular.dt, angular.explicit, angular.cache = m, m.opt.timestep, window.explicit, {}
        law = angular._law(0, 1)
        for gap in separations:
            d.qpos[0] = 0.2 + gap
            mujoco.mj_forward(m, d)
            actual = d.contact[0].exclude if d.ncon else None
            distance = d.contact[0].dist if d.ncon else gap
            if d.ncon:
                self.assertAlmostEqual(law.margin, d.contact[0].includemargin, places=12)
            for a, b in ((0, 1), (1, 0)):
                event = dict(geom_a=a, geom_b=b, separation_m=distance, force_n=(0.0, 0.0, 0.0))
                self.assertEqual(window.exclude(event), actual, (gap, a, b))
        loaded = dict(geom_a=0, geom_b=1, separation_m=80e-6, force_n=(0.0, 0.0, 0.001))
        self.assertEqual(list(window.rows([loaded])), [(loaded, 0)])

    def test_zero_margin_predictions_and_touching(self):
        self.check([0, 0], [0, 0], "", "<option/>", [-80e-6, -4e-6, 0.0, 4e-6, 20e-6, 80e-6])

    def test_implicit_explicit_and_overridden_windows(self):
        gaps = [
            -20e-6,
            40e-6,
            99e-6,
            101e-6,
            139e-6,
            141e-6,
            299e-6,
            301e-6,
            339.999e-6,
            340.001e-6,
            420e-6,
            599e-6,
            601e-6,
            730e-6,
        ]
        for pair in ("", '<contact><pair geom1="a" geom2="b" margin=".0001" gap=".00004"/></contact>'):
            for option in ("<option/>", '<option o_margin=".0003"><flag override="enable"/></option>'):
                with self.subTest(pair=pair, option=option):
                    self.check([0.0002, 0.0004], [0.00005, 0.000075], pair, option, gaps)


if __name__ == "__main__":
    unittest.main()
