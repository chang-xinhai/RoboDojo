"""Run the XPolicyLab DP server with a checkpoint trained on proprioception and four pad forces."""
import asyncio

import numpy as np

from XPolicyLab.policy.DP.model import Model as DPModel, encode_obs


PAD_ORDER = ("left_finger_0", "left_finger_1", "right_finger_0", "right_finger_1")


def pack_force_n(tactile):
    """Flatten pad-major [inward normal, image-right shear, image-down shear] in N."""
    result = np.empty((len(PAD_ORDER), 3), dtype=np.float32)
    for i, name in enumerate(PAD_ORDER):
        pad = tactile[name]
        normal = np.asarray(pad["normal_force_n"])
        shear = np.asarray(pad["shear_force_xy_n"])
        if normal.ndim != 0 or shear.shape != (2,):
            raise ValueError(f"Expected scalar normal and two shear components for {name}")
        result[i, 0] = normal.item()
        result[i, 1:] = shear
    if not np.isfinite(result).all():
        raise ValueError("Non-finite fingertip force in policy observation")
    return result.ravel()


class ForceDPModel(DPModel):
    def update_obs_batch(self, obs_list):
        encoded = []
        env_ids = []
        for obs in obs_list:
            data = encode_obs(obs, self.action_type, self.robot_action_dim_info)
            if "tactile" not in obs:
                raise ValueError("Force DP requires --tactile and force_enabled")
            data["agent_pos"] = np.concatenate((data["agent_pos"], pack_force_n(obs["tactile"]))).astype(np.float32)
            expected = self.model.obs_encoder.key_shape_map.get("agent_pos")
            if expected != data["agent_pos"].shape:
                raise ValueError(f"Force DP needs a checkpoint trained for agent_pos {data['agent_pos'].shape}, got {expected}")
            encoded.append(data)
            env_ids.append(obs["env_idx"])
        self.runner.update_obs(encoded, env_ids)
        self._latest_env_idx_list = env_ids


def main():
    from XPolicyLab.setup_policy_server import parse_args_and_config
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    cfg = parse_args_and_config()
    if cfg.get("protocol", "ws") != "ws":
        raise ValueError("Force DP requires the WebSocket policy protocol")
    server = PolicyServer(ForceDPModel(cfg), PolicyServerConfig(host=cfg["host"], port=int(cfg["port"])))
    asyncio.run(server.serve_forever())


if __name__ == "__main__":
    main()
