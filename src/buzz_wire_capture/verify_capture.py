"""Audit saved episode timestamps and camera/tactile data, streaming one frame at a time."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def inspect(directory):
    scene = json.loads((directory / "sensors.json").read_text())
    controls = {}
    tcp_poses = {}
    held_steps = set()
    with (directory / "trajectory.jsonl").open() as trace:
        for row in map(json.loads, trace):
            step = int(row["step"])
            if step != len(controls):
                raise ValueError("Missing or duplicate control tick")
            controls[step] = float(row["sim_time"])
            if "tcp_pose_wxyz" in row["observation"]:
                tcp_poses[step] = np.asarray(row["observation"]["tcp_pose_wxyz"])
            if row["observation"].get("grasp_active"):
                held_steps.add(step)
    frames = [json.loads(row) for row in (directory / "frames.jsonl").read_text().splitlines()]
    with h5py.File(directory / "sensors.h5", "r") as store:
        steps = store["step"][:, 0].astype(int)
        times = store["sim_time_s"][:, 0]
        if len(frames) != len(steps) or not np.all(np.diff(steps) > 0):
            raise ValueError("Invalid frame count or ordering")
        for i, (step, sec) in enumerate(zip(steps, times)):
            if frame_diff := abs(controls[step] - sec):
                raise ValueError(f"Frame/control timestamps differ by {frame_diff}")
            if frames[i]["index"] != i or frames[i]["step"] != step:
                raise ValueError("Frame reference mismatch")
        streams = {}
        for kind, cameras in scene.items():
            for name in cameras:
                group = store[kind + "/" + name]
                if any(dataset.shape[0] != len(steps) for dataset in group.values()):
                    raise ValueError(f"Incomplete stream {kind}/{name}")
                stats = {}
                for k in group:
                    stats[k] = {"shape": list(group[k].shape), "dtype": str(group[k].dtype)}
                changes, prev = [], None
                depths, tactile_peak, active, rgb_range = [], [], [], []
                held_optical, held_wand = [], []
                surface_pixels = Counter()
                normal_force, shear_force = [], []
                source_contacts = projected_contacts = 0
                normal_finite, visible_instances, native_motion_peaks = [], [], []
                for i in range(len(steps)):
                    im = group["rgb"][i]
                    rgb_range.append(int(im.max()) - int(im.min()))
                    if prev is not None:
                        changes.append(float(np.abs(im.astype(float) - prev).mean()))
                    prev = im
                    depths.append(float(np.isfinite(group["distance_to_image_plane"][i]).mean()))
                    if kind == "vision":
                        normals = group["normals"][i]
                        normal_finite.append(float(np.isfinite(normals).all(axis=-1).mean()))
                        visible_instances.append(int(np.unique(group["instance_id_segmentation_fast"][i]).size))
                        native_motion_peaks.append(float(np.nanmax(np.abs(group["motion_vectors"][i]))))
                    if kind == "tactile":
                        indentation = group["indentation_m"][i]
                        tactile_peak.append(float(indentation.max()))
                        mask = indentation > 1e-5
                        active.append(int(mask.sum()))
                        finger = frames[i]["cameras"]["tactile_" + name]
                        if steps[i] in held_steps:
                            held_optical.append(bool(active[-1]))
                        if "instance_id_segmentation_fast" in group:
                            labels = finger["instance_id_segmentation_fast"]["idToLabels"]
                            ids, counts = np.unique(group["instance_id_segmentation_fast"][i][mask], return_counts=True)
                            surfaces = {str(labels.get(str(k), k)): int(n) for k, n in zip(ids, counts)}
                            surface_pixels.update(surfaces)
                            if steps[i] in held_steps:
                                held_wand.append(any(key.startswith("/World/Wand/") for key in surfaces))
                        if "taxel_normal_force_n" in group:
                            window = finger["force_window"]
                            if not np.allclose(
                                [window["start_s"], window["end_s"]],
                                [times[max(i - 1, 0)], times[i]],
                                rtol=0,
                                atol=1e-9,
                            ):
                                raise ValueError(f"Noncontiguous force integration window on {name} at frame {i}")
                            count = int(group["taxel_contact_count"][i].sum())
                            if count != window["projected_contact_reports"] or count > window["source_contact_reports"]:
                                raise ValueError(f"Invalid count of integrated force samples on {name} at frame {i}")
                            if window.get("projection_method") == "sdk_anchor_v2":
                                anchors = int(group["taxel_friction_anchor_count"][i].sum())
                                if (
                                    anchors != window["projected_friction_anchors"]
                                    or anchors > window["source_friction_anchors"]
                                ):
                                    raise ValueError(f"Inconsistent friction-anchor count on {name} at frame {i}")
                            source_contacts += window["source_contact_reports"]
                            projected_contacts += count
                            normal_force.append(float(group["taxel_normal_force_n"][i].sum(dtype=np.float64)))
                            shear_force.append(float(group["taxel_shear_magnitude_n"][i].sum(dtype=np.float64)))
                decoded = int(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-count_frames",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=nb_read_frames",
                            "-of",
                            "csv=p=0",
                            str(directory / f"{kind}_{name}.mp4"),
                        ],
                        text=True,
                    ).strip()
                )
                if decoded != len(steps):
                    raise ValueError(f"Video decode length {kind}/{name}: {decoded} vs {len(steps)}")
                report = {
                    "channels": stats,
                    "decoded_video_frames": decoded,
                    "rgb_range_min": min(rgb_range),
                    "mean_frame_rgb_change": np.mean(changes).item() if changes else None,
                    "finite_depth_fraction_min": min(depths),
                    "finite_depth_fraction_max": max(depths),
                }
                if active:
                    spec = scene[kind][name]
                    depth_limit = spec["gel_reference_depth_m"] - spec["near_depth_m"]
                    report.update(
                        {
                            "threshold_m": 1e-5,
                            "active_frame_count": sum(i > 0 for i in active),
                            "max_active_pixels": max(active),
                            "peak_indentation_m": max(tactile_peak),
                            "max_observable_indentation_m": depth_limit,
                            "frames_within_10um_of_range_limit": sum(x >= depth_limit - 1e-5 for x in tactile_peak),
                            "peak_frame_index": int(np.argmax(tactile_peak)),
                            "peak_step": int(steps[np.argmax(tactile_peak)]),
                            "first_frame_active_pixels": active[0],
                            "last_frame_active_pixels": active[-1],
                            "sampled_grasp_active_frames": len(held_optical),
                            "optically_active_grasp_frames": sum(held_optical),
                        }
                    )
                if normal_finite:
                    report["native_rtx_attributes"] = dict(
                        min_fraction_finite_normals=min(normal_finite),
                        min_distinct_segmentation_ids=min(visible_instances),
                        max_distinct_segmentation_ids=max(visible_instances),
                        max_abs_motion_vector_component=max(native_motion_peaks),
                        frames_with_abs_motion_component_over_0p01=sum(x > 0.01 for x in native_motion_peaks),
                        motion_vector_temporal_basis="Internal RTX render pass during zero elapsed physics time",
                    )
                if kind == "tactile" and "instance_id_segmentation_fast" in group:
                    report.update(
                        optical_surface_pixel_counts=dict(surface_pixels),
                        optically_identified_wand_grasp_frames=sum(held_wand),
                    )
                if normal_force:
                    report["taxel_forces"] = dict(
                        source_points=source_contacts,
                        projected_points=projected_contacts,
                        nonzero_normal_frames=sum(x > 0 for x in normal_force),
                        peak_normal_sum_n=max(normal_force),
                        nonzero_tangential_frames=sum(x > 0 for x in shear_force),
                        peak_tangential_sum_n=max(shear_force),
                    )
                streams[kind + "/" + name] = report
        alignment = {}
        if tcp_poses:
            from task.RoboDojo.buzz_wire.robot import TCP_OFFSET

            wrist_offset = np.array(scene["vision"]["wrist"]["position"]) - TCP_OFFSET
            errors = []
            for frame in frames:
                pose = tcp_poses[frame["step"]]
                expected = pose[:3] + Rotation.from_quat(np.roll(pose[3:], -1)).apply(wrist_offset)
                measured = np.array(frame["cameras"]["wrist"]["cam2world_gl"])[:3, 3]
                errors.append(float(np.linalg.norm(expected - measured)))
            alignment = {
                "metric": "Euclidean error in wrist optical center from PhysX TCP, metres",
                "reset_error_m": errors[0],
                "max_dynamic_error_m": max(errors[1:], default=None),
                "frames_outside_0p1mm": [frames[i]["index"] for i, e in enumerate(errors) if e > 1e-4],
            }
        return {
            "wrist_alignment": alignment,
            "frames": len(steps),
            "control_rows_including_reset": len(controls),
            "first_step": int(steps[0]),
            "last_step": int(steps[-1]),
            "sim_duration_s": float(times[-1] - times[0]),
            "streams": streams,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = inspect(args.directory)
    (args.directory / "sensor_qa.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
