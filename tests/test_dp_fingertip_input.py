"""Run in the XPolicyLab DP environment. No policy weights or simulator are required."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from src.eval_client.dp_fingertip_force import ForceDPModel, PAD_ORDER
from diffusion_policy.env_runner.dp_runner import DPRunner


def observation(env_idx):
    state = {}
    for side in ("left", "right"):
        state[f"{side}_arm_joint_state"] = np.zeros(6, dtype=np.float32)
        state[f"{side}_ee_joint_state"] = np.zeros(1, dtype=np.float32)
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    return dict(env_idx=env_idx, state=state,
                vision={k: {"color": image} for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                tactile={p: {"normal_force_n": 0., "shear_force_xy_n": [0., 0.]} for p in PAD_ORDER})


class Probe:
    device = "cpu"

    def __init__(self):
        self.obs_encoder = SimpleNamespace(key_shape_map={"agent_pos": (26,)})

    def predict_action(self, inputs):
        self.inputs = inputs
        return {"action": torch.zeros(len(inputs["agent_pos"]), 1, 14)}


class ForceDPTests(unittest.TestCase):
    def setUp(self):
        self.dp = ForceDPModel.__new__(ForceDPModel)
        self.dp.action_type = "joint"
        self.dp.robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        self.dp.runner = DPRunner(n_obs_steps=2, n_action_steps=1)
        self.dp.model = Probe()

    def test_single_and_batch_to_predict_action(self):
        first, second = observation(3), observation(0)
        self.dp.update_obs_batch([first, second])
        changed = deepcopy(first)
        changed["tactile"]["right_finger_0"] = {"normal_force_n": 4., "shear_force_xy_n": [-2., .5]}
        self.dp.update_obs(changed)
        self.dp.get_action_batch([0, 3])
        state = self.dp.model.inputs["agent_pos"].numpy()
        expected = np.zeros((2, 2, 26), dtype=np.float32)
        expected[1, 1, 20:23] = [4., -2., .5]
        np.testing.assert_array_equal(state, expected)
        for key in ("head_cam", "left_cam", "right_cam"):
            self.assertFalse(self.dp.model.inputs[key].any())

    def test_malformed_input_rejected_before_batch_is_stored(self):
        for invalid in ({"normal_force_n": 2., "shear_force_xy_n": [1.]},
                        {"normal_force_n": np.nan, "shear_force_xy_n": [1., 0.]}):
            bad = observation(1)
            bad["tactile"]["left_finger_1"] = invalid
            with self.assertRaises(ValueError):
                self.dp.update_obs_batch([observation(0), bad])
            self.assertFalse(self.dp.runner.obs_list[0])
        bad = observation(1)
        del bad["tactile"]["left_finger_0"]
        with self.assertRaises(KeyError):
            self.dp.update_obs(bad)
        self.dp.model.obs_encoder.key_shape_map["agent_pos"] = (14,)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.dp.update_obs(observation(1))


if __name__ == "__main__":
    unittest.main()
