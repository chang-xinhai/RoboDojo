"""One-kilogram rigid contact check for the RoboExact Isaac Sim 6.2 environment.

From the repository root: python -m scripts.check_fingertip_force_physics --device cuda:0
Exercises the native backend and pad projection independently of robot assets or policies.
"""
import argparse
import json

import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation

from env.camera_manager.capture.fingertip_force import read_pad_force


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    args = parser.parse_args()
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    cfg = SimulationCfg(dt=0.004, device=args.device, physics=PhysxCfg())
    with launch_simulation(cfg, args):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils import configclass, instantiate
        from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

        @configclass
        class LoadScene(InteractiveSceneCfg):
            floor = AssetBaseCfg(prim_path="/World/Floor", spawn=sim_utils.GroundPlaneCfg())
            load = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Load",
                spawn=sim_utils.CuboidCfg(
                    size=(0.1, 0.1, 0.1), activate_contact_sensors=True,
                    mass_props=sim_utils.MassCfg(mass=1.0),
                    rigid_props=PhysxRigidBodyCfg(linear_damping=0.0, angular_damping=0.0),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 0.09)),
            )
            contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Load", track_pose=True,
                                       track_friction_forces=True, max_contact_data_count_per_prim=0)

        sim = sim_utils.SimulationContext(cfg)
        scene = instantiate(LoadScene(num_envs=1, env_spacing=1.0))
        sim.reset()
        # The test pad is the cube's bottom face. Tangent right is world +X
        # at rest; a downward-facing pad has positive compression toward +Z.
        spec = {"normal": (0, 0, -1), "image_right": (1, 0, 0)}
        sensor = scene["contact"]

        def tick():
            scene.write_data_to_sim()
            sim.step()
            scene.update(cfg.dt)
            return read_pad_force(sensor, spec, 1)[0]

        air = tick()
        samples = np.stack([tick() for _ in range(250)])
        resting = np.median(samples[-50:], axis=0)
        drag = {}
        for speed in (0.20, -0.20):
            velocity = torch.tensor([[speed, 0., 0., 0., 0., 0.]], device=args.device)
            scene["load"].write_root_velocity_to_sim_index(root_velocity=velocity)
            first_steps = np.stack([tick() for _ in range(4)])
            drag[str(speed)] = float(np.mean(first_steps[:, 0]))
            for _ in range(80):
                tick()
        print(json.dumps({"air_N": air.tolist(), "rest_N": resting.tolist(), "slide_right_N": drag}))
        if np.linalg.norm(air) > 0.1 or abs(resting[2] - 9.81) > 0.5 or np.linalg.norm(resting[:2]) > 0.2:
            raise RuntimeError("Air or static load outside this rigid-fixture test tolerance.")
        if not (drag["0.2"] < -0.1 and drag["-0.2"] > 0.1):
            raise RuntimeError("Expected the signed shear to oppose each sliding direction.")


if __name__ == "__main__":
    main()
