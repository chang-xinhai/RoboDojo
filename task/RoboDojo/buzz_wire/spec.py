"""Frozen scene and official RoboARC task predicate shared by the PhysX port."""

import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml


def verify_release(instance_dir, roboarc_root, instance):
    canonical = json.dumps(instance, sort_keys=True, separators=(",", ":"), allow_nan=False)
    identity = hashlib.sha256(canonical.encode()).hexdigest()
    for path in sorted(
        (roboarc_root / "tasks").glob("roboarc-buzz-wire-3d-*-privileged/environment/runtime_binding*.json")
    ):
        binding = json.loads(path.read_text())
        if identity != binding["instance_sha256"]:
            continue
        for name, expected in binding["asset_files"].items():
            if hashlib.sha256((instance_dir / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen RoboARC asset digest mismatch: {name}")
        return {"canonical_instance_sha256": identity, "binding": str(path.relative_to(roboarc_root))}
    raise ValueError(f"Unknown frozen RoboARC buzz wire instance: {identity}")


def load_spec(instance_dir, roboarc_root):
    instance_dir, roboarc_root = Path(instance_dir), Path(roboarc_root)
    sys.path.insert(0, str(roboarc_root.resolve() / "source"))
    from topogym.assets.geometry.buzz_wire_3d import SpatialWire, endpoint_pose
    from topogym.config.registry import task_definition

    instance = json.loads((instance_dir / "instance.json").read_text())
    if instance["task"] != "buzz_wire_3d":
        raise ValueError(f"Unexpected frozen task {instance['task']}")
    release = verify_release(instance_dir, roboarc_root, instance)
    config = instance["simulator"]
    scene_dir = instance_dir / config["mujoco_scene"]
    xml = ET.parse(scene_dir / "scene.xml")
    source_task = task_definition(instance["task"], instance["variation_id"], instance["seed"])
    task = source_task(config["task_parameters"], seed=instance["seed"])
    task.layout = task.build_layout()
    task.route = SpatialWire(task.layout)
    body = xml.find(".//worldbody/body[@name='wire::wire']")
    task.origin = np.fromstring(body.get("pos"), sep=" ")
    task.table_height_m = float(task.origin[2])
    task.rail = task.route.rail + task.origin
    end_pos, end_rot = endpoint_pose(task.route, 1)
    start_node = xml.find(".//worldbody/body[@name='wand::wand']")
    start_pose = np.r_[np.fromstring(start_node.get("pos"), sep=" "), np.fromstring(start_node.get("quat"), sep=" ")]
    cameras_yaml = roboarc_root / "source/topogym/config/profiles/camera_configs/buzz_wire_3d_observation.yaml"
    base = yaml.safe_load(cameras_yaml.with_name("panda_robotiq_observation.yaml").read_text())
    overlay = yaml.safe_load(cameras_yaml.read_text())["cameras"]
    cameras = {}
    for name, defaults in base["cameras"].items():
        camera = {**defaults, **overlay.get(name, {})}
        attach = camera.get("attach", {})
        cameras[name] = dict(
            parent_path="/World/Robot/hand" if attach.get("enabled") else None,
            position=attach.get("offset_pos", camera["pos"]),
            target=attach.get("offset_lookat", camera["lookat"]),
            up=attach.get("offset_up", camera["up"]),
            fov_y_deg=camera["fov"],
            near=camera["near"],
            far=camera["far"],
            resolution=camera["res"],
        )
    spec = dict(
        variation_id=instance["variation_id"],
        seed=instance["seed"],
        appearance_seed=instance.get("derived_from", {}).get("appearance_seed", 0),
        task=instance["task"],
        instruction=instance["text"],
        frame="world_z_up_meters",
        cameras=cameras,
        rail_world_m=task.rail.tolist(),
        start_pose_wxyz=start_pose.tolist(),
        finish_pose_wxyz=np.r_[end_pos + task.origin, end_rot.as_quat()[[3, 0, 1, 2]]].tolist(),
        grip_local_m=config["grasp_assist"]["targets"][0]["center_m"],
        grip_radius_m=config["grasp_assist"]["targets"][0]["radius_m"],
        aperture_m=task.layout.loop_radius_m - task.layout.loop_tube_radius_m - task.layout.wire_radius_m,
        wire_radius_m=task.layout.wire_radius_m,
        loop_centerline_radius_m=task.layout.loop_radius_m,
        wand_tube_radius_m=task.layout.loop_tube_radius_m,
        table_height_m=task.table_height_m,
        physics_dt=config["physics_dt_s"],
        solver_substeps=config["solver_substeps"],
        control_dt=1 / instance["control_hz"],
        home_action=instance["reset_joint_targets"],
    )
    # Source terminal predicate accepts either face of the ring after a
    # half-turn about the local shaft. Expose its two exact target poses.
    from scipy.spatial.transform import Rotation

    alternate = end_rot * Rotation.from_euler("x", 180, degrees=True)
    spec["finish_pose_equivalents_wxyz"] = [
        spec["finish_pose_wxyz"],
        np.r_[end_pos + task.origin, alternate.as_quat()[[3, 0, 1, 2]]].tolist(),
    ]
    spec["terminal_thresholds"] = dict(task.config["terminal"])
    spec["source_release"] = release
    return spec, task, instance, xml, scene_dir
