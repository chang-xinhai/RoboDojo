"""Three calibrated RTX cameras and two simulated optical tactile pads."""

from copy import deepcopy
from pathlib import Path

import numpy as np


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _camera(stage, path, position, target, up, width, height, fov, clip):
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, path)
    forward = _unit(np.subtract(target, position))
    right = _unit(np.cross(forward, up))
    matrix = np.eye(4)
    # Gf transforms use row vectors, USD cameras look along -Z with +Y up.
    matrix[:3, :3] = np.stack((right, np.cross(right, forward), -forward))
    matrix[3, :3] = position
    camera.AddTransformOp().Set(Gf.Matrix4d(matrix.tolist()))
    aperture = 20.0 * np.tan(np.deg2rad(fov / 2))
    camera.CreateFocalLengthAttr(10.0)
    camera.CreateVerticalApertureAttr(float(aperture))
    camera.CreateHorizontalApertureAttr(float(aperture * width / height))
    camera.CreateClippingRangeAttr(Gf.Vec2f(*clip))
    return camera


class CameraRig:
    def __init__(self, task, calibration_root):
        from isaaclab_assets.sensors import GELSIGHT_R15_CFG
        from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_render import GelsightRender
        import omni.replicator.core as rep

        self.rep = rep
        self.stage = task.stage
        self.roots = []
        self.cameras = {}
        self.annotators = {}
        description = task.describe()
        self.description = {"vision": {}, "tactile": {}}
        rep.orchestrator.set_capture_on_play(False)
        for name, src in description["cameras"].items():
            parent = src.get("parent_path") or "/World"
            size = list(src["resolution"])
            path = parent + "/Capture_" + name
            camera = _camera(
                self.stage,
                path,
                src["position"],
                src["target"],
                src["up"],
                *size,
                src["fov_y_deg"],
                (src.get("near", 0.01), src.get("far", 5.0)),
            )
            self._attach(
                name,
                camera,
                size,
                [
                    "rgb",
                    "distance_to_image_plane",
                    "normals",
                    "instance_id_segmentation_fast",
                    "motion_vectors",
                    "camera_params",
                ],
            )
            self.description["vision"][name] = dict(
                **src,
                camera_path=path,
                motion_vectors_source=(
                    "Native RTX render-pass motion vectors produced during a paused-time sensor capture. "
                    "Temporal baseline is a renderer pass and can differ from the stored image-frame interval."
                ),
            )
        if set(self.cameras) != {"agentview", "front_oblique", "wrist"}:
            raise ValueError("Expected exactly the three source cameras")

        # Source Robotiq 2F85 pad_box1 and pad_box2 have inner surfaces at
        # y=-6.6 mm. Fit the original complete 22 x 37.5 mm contact face
        # inside the RTX field at skin depth. Mask the surrounding margin.
        self.gel_depth = 0.0106
        self.near_depth = 0.01001
        pad_size = [240, 320]
        mounts = description["tactile_mounts"]
        for name, mount in mounts.items():
            parent = mount["parent_path"]
            if not self.stage.GetPrimAtPath(parent).IsValid():
                raise ValueError(f"Missing source pad body {parent}")
            physical_width, physical_height = float(mount["width_m"]), float(mount["height_m"])
            width = 1.03 * max(physical_width, physical_height * pad_size[0] / pad_size[1]) * self.gel_depth / 0.010
            height = width * pad_size[1] / pad_size[0]
            normal = _unit(mount["normal"])
            up = _unit(np.cross(mount["image_right"], normal))
            center = np.asarray(mount["center"])
            fov = np.rad2deg(2.0 * np.arctan(height / (2 * self.gel_depth)))
            path = parent + "/OpticalTactile"
            camera = _camera(
                self.stage, path, center - 0.010 * normal, center, up, *pad_size, fov, (self.near_depth, self.gel_depth)
            )
            self._attach(
                "tactile_" + name,
                camera,
                pad_size,
                ["distance_to_image_plane", "instance_id_segmentation_fast", "camera_params"],
            )
            self.description["tactile"][name] = dict(
                camera_path=path,
                parent_path=parent,
                center_local_m=center.tolist(),
                outward_normal_local=normal.tolist(),
                image_up_local=up.tolist(),
                near_depth_m=self.near_depth,
                gel_reference_depth_m=self.gel_depth,
                max_observable_indentation_m=self.gel_depth - self.near_depth,
                depth_limit="Surfaces nearer than the clipping plane are unobserved; deeper compression is unresolved.",
                width_m=width,
                height_m=height,
                physical_pad_width_m=physical_width,
                physical_pad_height_m=physical_height,
                nominal_r15_mm_per_pixel=float(GELSIGHT_R15_CFG.mm_per_pixel),
                nominal_r15_width_m=pad_size[0] * GELSIGHT_R15_CFG.mm_per_pixel / 1000,
                nominal_r15_height_m=pad_size[1] * GELSIGHT_R15_CFG.mm_per_pixel / 1000,
                optical_reference_mm_per_pixel=width * 1000 / pad_size[0],
                photometry=(
                    "Native R15 240x320 image-space calibration reused over the larger 2F85 field. "
                    "Photometric calibration uses the R15 response at an adapted 2F85 spatial scale."
                ),
                resolution=pad_size,
                model="RTX axial depth and Isaac Lab TacSL GelSight R15 optical renderer",
            )
        if len(self.description["tactile"]) != 2:
            raise ValueError("Expected two source finger pads")
        cfg = deepcopy(GELSIGHT_R15_CFG)
        cfg.base_data_path = str(Path(calibration_root).resolve())
        widths = {float(m["width_m"]) for m in self.description["tactile"].values()}
        if len(widths) != 1:
            raise ValueError("A shared tactile renderer requires equal pad pixel pitches")
        cfg.mm_per_pixel = widths.pop() * 1000 / pad_size[0]
        self.renderer = GelsightRender(cfg, device="cuda:0")

    def _attach(self, name, camera, size, modalities):
        path = str(camera.GetPath())
        product = self.rep.create.render_product(path, tuple(size))
        self.roots.append(product)
        self.cameras[name] = camera
        self.annotators[name] = {}
        for kind in modalities:
            params = {"colorize": False} if kind == "instance_id_segmentation_fast" else None
            sensor = self.rep.AnnotatorRegistry.get_annotator(kind, init_params=params)
            sensor.attach([product])
            self.annotators[name][kind] = sensor

    def capture(self):
        import torch

        self.rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        images = {}
        info = {}
        for name, modalities in self.annotators.items():
            group = {}
            for kind, reader in modalities.items():
                payload = reader.get_data()
                if kind == "camera_params":
                    # Replicator view transforms act on row vectors in OpenGL coordinates.
                    view = np.asarray(payload["cameraViewTransform"]).reshape(4, 4).T
                    width, height = payload["renderProductResolution"]
                    focal = (
                        payload["cameraFocalLength"] * np.array([width, height]) / np.asarray(payload["cameraAperture"])
                    )
                    info.setdefault(name, {}).update(
                        camera_params=payload,
                        extrinsic_cv=(np.diag([1.0, -1.0, -1.0, 1.0]) @ view)[:3],
                        cam2world_gl=np.linalg.inv(view),
                        intrinsic_cv=[[focal[0], 0, width / 2], [0, focal[1], height / 2], [0, 0, 1]],
                    )
                    continue
                if isinstance(payload, dict):
                    info.setdefault(name, {})[kind] = payload.get("info", {})
                    payload = payload["data"]
                raw = np.asarray(payload)
                if raw.size == 0:
                    raise RuntimeError(f"Empty RTX frame from {name}/{kind}")
                group[kind] = raw.copy()
            if name.startswith("tactile_"):
                depth = group["distance_to_image_plane"]
                spec = self.description["tactile"][name.removeprefix("tactile_")]
                h, w = depth.shape
                xs = ((np.arange(w) + 0.5) / w - 0.5) * spec["width_m"] * 0.010 / self.gel_depth
                ys = ((np.arange(h) + 0.5) / h - 0.5) * spec["height_m"] * 0.010 / self.gel_depth
                footprint = (abs(ys) <= spec["physical_pad_height_m"] / 2)[:, None] & (
                    abs(xs) <= spec["physical_pad_width_m"] / 2
                )[None, :]
                group["pad_roi_mask"] = footprint
                valid = footprint & np.isfinite(depth) & (depth >= self.near_depth) & (depth < self.gel_depth)
                indentation = np.where(valid, self.gel_depth - depth, 0.0).astype(np.float32)
                group["indentation_m"] = indentation
                tensor = torch.from_numpy(indentation).to(self.renderer.device).reshape(1, 320, 240)
                group["rgb"] = self.renderer.render(tensor)[0].cpu().numpy()
                images["tactile/" + name.removeprefix("tactile_")] = group
            else:
                group["rgb"] = group["rgb"][..., :3]
                group["normals"] = group["normals"][..., :3]
                group["motion_vectors"] = group["motion_vectors"][..., :2]
                images["vision/" + name] = group
        return images, info

    def close(self):
        for product in self.roots:
            product.destroy()


def check_wrist_pose(observation, mount, metadata):
    """Check render alignment against the independently measured PhysX TCP."""
    from scipy.spatial.transform import Rotation

    from task.RoboDojo.buzz_wire.robot import TCP_OFFSET

    pose = np.asarray(observation["tcp_pose_wxyz"])
    hand_rotation = Rotation.from_quat(np.roll(pose[3:], -1))
    local_position = np.asarray(mount["position"])
    expected_position = pose[:3] + hand_rotation.apply(local_position - TCP_OFFSET)
    forward = _unit(np.asarray(mount["target"]) - local_position)
    right = _unit(np.cross(forward, mount["up"]))
    optical_axes = np.column_stack((right, np.cross(right, forward), -forward))
    expected_rotation = hand_rotation * Rotation.from_matrix(optical_axes)
    _check_pose(metadata, expected_position, expected_rotation, "wrist")


def _check_pose(metadata, expected_position, expected_rotation, name):
    from scipy.spatial.transform import Rotation

    optical_pose = metadata["cam2world_gl"]
    position_error = np.linalg.norm(optical_pose[:3, 3] - expected_position)
    angle_error = (expected_rotation.inv() * Rotation.from_matrix(optical_pose[:3, :3])).magnitude()
    metadata["physx_pose_error_m"] = float(position_error)
    metadata["physx_pose_error_rad"] = float(angle_error)
    if position_error > 1e-4 or angle_error > 1e-3:
        raise RuntimeError(f"RTX {name} pose differs from PhysX by {position_error:g} m, {angle_error:g} rad")


def check_finger_poses(task, pad_specs, metadata):
    """Verify that both RTX gel planes track the independently simulated jaws."""
    from scipy.spatial.transform import Rotation

    links = np.asarray(task.robot.view.get_link_transforms())[0]
    names = task.robot.view.shared_metatype.link_names
    for side, spec in pad_specs.items():
        link = links[names.index(spec["parent_path"].split("/")[-1])]
        pad_rotation = Rotation.from_quat(link[3:])
        normal = np.array(spec["outward_normal_local"])
        up = np.array(spec["image_up_local"])
        center = np.array(spec["center_local_m"]) - 0.010 * normal
        position = link[:3] + pad_rotation.apply(center)
        axes = np.column_stack((np.cross(normal, up), up, -normal))
        name = "tactile_" + side
        _check_pose(metadata[name], position, pad_rotation * Rotation.from_matrix(axes), name)
