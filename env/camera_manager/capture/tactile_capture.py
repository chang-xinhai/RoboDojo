"""Render optical indentation on the existing X5 jaws with native RTX and TacSL.

The virtual gel defines a reference plane outside each inner jaw. RTX samples
live rigid and deformable geometry, and Isaac Lab's Taxim renderer converts the
resulting optical height map into tactile RGB.
"""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation
import torch


class TactileCapture:
    """Scene-owned, role-batched cameras for two pads on each target gripper.

    Public ``cameras`` and ``pad_specs`` expose native poses and nominal geometry
    to diagnostics. Camera quaternions in the specs are XYZW in ROS convention
    (+Z forward, +Y down). Output images use the calibrated Taxim 320x240 grid.
    """

    IMAGE_HEIGHT = 320
    IMAGE_WIDTH = 240
    PAD_WIDTH_M = 0.006

    def __init__(self, config, robot_manager):
        self.config = config
        self.robot_manager = robot_manager
        self.num_envs = robot_manager.num_envs
        self.device = str(robot_manager.device)
        self.cameras = {}
        self.pad_specs = {}
        self._renderer = None
        self._frames = {}
        self._scene_keys = {}
        self.force_enabled = bool(config.get("force_enabled", True))
        self.force_sensors = {}
        self._clock = None
        # Leave clearance to the opposite jaw at empty closure (~0.807 mm).
        self.thickness_m = float(config.get("gel_thickness_m", 0.0006))
        self.camera_distance_m = float(config.get("camera_distance_m", 0.010))
        self.shell_clearance_m = float(config.get("shell_clearance_m", 0.00001))
        self.contact_threshold_m = float(config.get("contact_threshold_m", 0.00001))
        if not 0 < self.shell_clearance_m < self.thickness_m < self.camera_distance_m:
            raise ValueError("Tactile geometry requires 0 < shell_clearance < gel_thickness < camera_distance.")
        if not 0 <= self.contact_threshold_m < self.thickness_m:
            raise ValueError("Tactile contact threshold must be nonnegative and smaller than gel thickness.")

    def scene_configs(self):
        """Declare native cameras under verified fingertip link frames."""
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg
        from isaaclab_physx.renderers import IsaacRtxRendererCfg

        self.pad_specs.clear()
        self._scene_keys.clear()
        configs = {}
        targets = [r for r in self.robot_manager.robot_list if r.type == "target"]
        if len(targets) != 2:
            raise ValueError("Optical tactile sensing currently requires the dual-arm profile (two target grippers).")
        for side, robot in zip(("left", "right"), targets):
            for index, mount in enumerate(self._mounts(robot.robot_name)):
                name = f"{side}_finger_{index}"
                center = np.asarray(mount["surface_center"], dtype=np.float64)
                normal = np.asarray(mount["normal"], dtype=np.float64)
                right = np.asarray(mount["image_right"], dtype=np.float64)
                down = np.cross(normal, right)
                rotation = Rotation.from_matrix(np.column_stack((right, down, normal))).as_quat()
                position = center - normal * self.camera_distance_m
                nominal = self.camera_distance_m + self.thickness_m
                width_m = self.PAD_WIDTH_M
                height_m = width_m * self.IMAGE_HEIGHT / self.IMAGE_WIDTH
                # FOV at the virtual gel reference plane covers the measured pad.
                focal_length = 10.0
                aperture = focal_length * width_m / nominal
                spec = dict(
                    mount,
                    name=name,
                    robot=robot.robot_name,
                    parent_path=f"{robot.SceneCfg.prim_path}/{mount['link']}",
                    camera_pos=position.tolist(),
                    camera_rot=rotation.tolist(),
                    nominal_depth_m=nominal,
                    thickness_m=self.thickness_m,
                    width_m=width_m,
                    height_m=height_m,
                    image_height=self.IMAGE_HEIGHT,
                    image_width=self.IMAGE_WIDTH,
                )
                self.pad_specs[name] = spec
                key = f"tactile_{name}"
                self._scene_keys[name] = key
                cfg = CameraCfg(
                    prim_path=f"{spec['parent_path']}/OpticalTactile",
                    height=self.IMAGE_HEIGHT,
                    width=self.IMAGE_WIDTH,
                    update_period=0.0,
                    update_latest_camera_pose=True,
                    offset=CameraCfg.OffsetCfg(pos=tuple(position), rot=tuple(rotation), convention="ros"),
                    spawn=PinholeCameraCfg(
                        focal_length=focal_length,
                        horizontal_aperture=aperture,
                        vertical_aperture=aperture * self.IMAGE_HEIGHT / self.IMAGE_WIDTH,
                        clipping_range=(self.camera_distance_m + self.shell_clearance_m, nominal),
                    ),
                    # Select RTX Minimal for this product. On pinned Lab, a
                    # depth-only product otherwise disables color process-wide.
                    data_types=["distance_to_image_plane", "simple_shading_constant_diffuse"],
                    renderer_cfg=IsaacRtxRendererCfg(),
                )
                cfg.validate_config()
                configs[key] = cfg
                if self.force_enabled:
                    from isaaclab.sensors import ContactSensorCfg

                    configs[f"force_{name}"] = ContactSensorCfg(
                        prim_path=spec["parent_path"], update_period=0.0, track_pose=True,
                        track_friction_forces=True, max_contact_data_count_per_prim=0,
                    )
        return configs

    @staticmethod
    def _mounts(robot_name):
        """Measured local faces of the repository's original X5 meshes.

        X5 STL: distal planar face at X=.056..071, Y=+/- .024494417;
        Z span at X=.063 contains the 6x8 mm optical rectangle.
        """
        if robot_name == "x5":
            return [
                dict(
                    link="link7",
                    surface_center=(0.063, -0.024494417, 0.000104),
                    normal=(0, -1, 0),
                    image_right=(0, 0, 1),
                ),
                dict(
                    link="link8",
                    surface_center=(0.063, 0.024494417, 0.000104),
                    normal=(0, 1, 0),
                    image_right=(0, 0, -1),
                ),
            ]
        raise ValueError(f"No geometry-verified optical tactile mount for robot {robot_name!r}.")

    def bind(self, sim):
        """Bind scene cameras and official calibration after PHYSICS_READY."""
        from isaaclab_assets.sensors import GELSIGHT_R15_CFG
        from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_render import GelsightRender

        self._frames.clear()
        self.cameras = {name: sim.scene[key] for name, key in self._scene_keys.items()}
        self._clock = sim.sim
        self.force_sensors = {name: sim.scene[f"force_{name}"] for name in self.cameras} if self.force_enabled else {}
        for name, sensor in self.force_sensors.items():
            if not sensor.is_initialized or sensor.num_instances != self.num_envs:
                raise RuntimeError(f"Contact sensor for {name} was not initialized for all environments.")
        for name, camera in self.cameras.items():
            if not camera.is_initialized or camera.num_instances != self.num_envs:
                raise RuntimeError(f"Optical tactile camera {name} is not initialized for all environments.")

        cfg = deepcopy(GELSIGHT_R15_CFG)
        cfg.mm_per_pixel = self.PAD_WIDTH_M * 1000.0 / self.IMAGE_WIDTH
        if calibration_root := self.config.get("calibration_root"):
            cfg.base_data_path = str(calibration_root)
        renderer = GelsightRender(cfg, device=self.device)
        if renderer.background.shape != (self.IMAGE_HEIGHT, self.IMAGE_WIDTH, 3):
            raise ValueError("TacSL background dimensions must match the R15 320x240 calibration grid.")
        self._renderer = renderer

    @staticmethod
    def indentation_from_depth(depth, nominal_depth_m, near_depth_m):
        """Reject background/invalid rays; return positive optical indentation."""
        valid = torch.isfinite(depth) & (depth >= near_depth_m) & (depth < nominal_depth_m)
        return torch.where(valid, nominal_depth_m - depth, torch.zeros_like(depth)).to(torch.float32)

    def capture(self):
        """Read the caller's completed native render without stepping physics.

        The fixed gel reference is independent of task reset poses. The near
        clip suppresses the original jaw and surfaces at the same depth.
        """
        if not self.cameras:
            raise RuntimeError("Bind optical tactile cameras before capture.")
        frames = {}
        if self.force_enabled:
            from env.camera_manager.capture.fingertip_force import read_pad_force

            step = self._clock.get_physics_step_count()
            time_s = step * self._clock.get_physics_dt()
        for name, camera in self.cameras.items():
            camera.update(0.0, force_recompute=True)
            depth = camera.data.output["distance_to_image_plane"].torch[..., 0]
            spec = self.pad_specs[name]
            indentation = self.indentation_from_depth(
                depth, spec["nominal_depth_m"], self.camera_distance_m + self.shell_clearance_m
            )
            rgb = self._renderer.render(indentation)
            frames[name] = {
                "rgb": rgb.cpu().numpy(),
                "indentation": indentation.cpu().numpy(),
            }

            if self.force_enabled:
                frames[name]["force"] = read_pad_force(self.force_sensors[name], spec, self.num_envs)
                frames[name]["force_step"] = step
                frames[name]["force_time"] = time_s
        if self.force_enabled and self._clock.get_physics_step_count() != step:
            raise RuntimeError("Physics advanced during tactile observation capture.")
        self._frames = frames

    def observation(self, env_idx):
        """Return independent HWC RGB and HW metric geometry snapshots."""
        if not 0 <= env_idx < self.num_envs:
            raise IndexError("Tactile environment index out of range.")
        if not self._frames:
            raise RuntimeError("Capture tactile observations before reading them.")
        result = {
            name: {
                "rgb": frame["rgb"][env_idx].copy(),
                "indentation": frame["indentation"][env_idx].copy(),
                "contact": bool(np.any(frame["indentation"][env_idx] > self.contact_threshold_m)),
            }
            for name, frame in self._frames.items()
        }

        for name, frame in self._frames.items():
            if "force" in frame:
                vector = frame["force"][env_idx]
                result[name].update(
                    normal_force_n=float(vector[2]),
                    shear_force_xy_n=vector[:2].copy(),
                    force_physics_step=frame["force_step"],
                    force_sim_time_s=frame["force_time"],
                    force_source="physx_rigid_finger_link",
                )
        return result

    def reset(self):
        self._frames.clear()

    def destroy(self):
        """Release local buffers and references to scene-owned cameras."""
        self._frames.clear()
        self._renderer = None
        self.cameras.clear()
        self.force_sensors.clear()
        self._clock = None
