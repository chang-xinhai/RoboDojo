"""Exercises same-articulation cancellation and the free-body point Jacobian without Kit startup."""

from types import SimpleNamespace
import unittest

import numpy as np

from task.RoboDojo.roboarc_lite.core.contact_mobility import NormalMobility


class TestNormalMobility(unittest.TestCase):
    def test_shared_coordinate_motor_armature_and_static_base(self):
        jac = np.zeros((1, 2, 6, 1))
        jac[0, :, 0, 0] = [1.0, 3.0]
        arm = SimpleNamespace(
            shared_metatype=SimpleNamespace(link_names=["base", "one", "two"]),
            prim_paths=["/A"],
            max_links=3,
            get_jacobians=lambda: jac,
            get_generalized_mass_matrices=lambda: np.array([[[4.0]]]),
            get_dof_armatures=lambda: np.array([[2.0]]),
        )
        rigid = SimpleNamespace(
            prim_paths=["/A/base", "/A/one", "/A/two"],
            get_inv_masses=lambda: np.ones((3, 1)),
            get_coms=lambda: np.zeros((3, 7)),
        )
        value = NormalMobility(SimpleNamespace(arts=[(0, arm, None, None, None)]), rigid)
        poses = np.tile([0, 0, 0, 0, 0, 0, 1], (3, 1)).astype(float)
        contacts = np.array([[1, 2], [2, 1], [0, 2], [2, 3]])
        actual = value.evaluate(*contacts.T, np.zeros((4, 3)), np.tile([1, 0, 0], (4, 1)), poses, np.zeros((3, 3, 3)))
        np.testing.assert_allclose(actual, [4 / 6, 4 / 6, 9 / 6, 9 / 6])

    def test_eccentric_point_uses_world_center_of_mass(self):
        rigid = SimpleNamespace(
            prim_paths=["/body"],
            get_inv_masses=lambda: np.array([[0.5]]),
            get_coms=lambda: np.array([[0, 0.05, 0, 0, 0, 0, 1]]),
        )
        value = NormalMobility(SimpleNamespace(arts=[]), rigid)
        result = value.evaluate(
            [0],
            [1],
            np.array([[0, 0.08, 0]]),
            np.array([[1, 0, 0]]),
            np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=float),
            np.array([np.diag([1, 2, 4])]),
        )
        np.testing.assert_allclose(result, [0.5 + 4 * 0.03**2])


if __name__ == "__main__":
    unittest.main()
