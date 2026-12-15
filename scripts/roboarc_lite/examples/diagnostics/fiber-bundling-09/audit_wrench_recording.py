"""Compare a full Fiber Bundling capture with its independent seed-zero replay."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np
import orjson


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return orjson.loads(path.read_bytes())


def audit_states(capture, reference, controls):
    fields = {
        "joint_positions": "joint_positions",
        "joint_velocities": "joint_velocities",
        "joint_efforts": "joint_efforts",
        "grade": "grade",
        "physics_tick": "physics_step",
        "physical_time_s": "sim_time",
    }
    with h5py.File(reference / "physical-state.h5", "r") as archive:
        require(np.array_equal(archive["control"][:], np.arange(controls + 1)), "reference control clock")
        expected = {key: archive[key][:] for key in fields}
    with gzip.open(capture / "states.jsonl.gz", "rb") as stream:
        rows = [orjson.loads(line) for line in stream]
    require([r["step"] for r in rows] == list(range(controls + 1)), "recorded control clock")
    errors = {}
    for key, field in fields.items():
        observed = np.asarray([row[field] for row in rows])
        require(np.array_equal(observed, expected[key]), f"mismatched telemetry {key}")
        errors[key] = float(np.max(np.abs(observed - expected[key])))
    return errors, expected


def audit_cameras(capture, media, states):
    with (capture / "camera_frames.jsonl").open("rb") as stream:
        frames = [orjson.loads(line) for line in stream]
    require(len(frames) == media["image_frames_per_camera"] and frames, "missing frames")
    steps = [frame["control_step"] for frame in frames]
    require(steps[0] == 0 and steps[-1] == len(states["physics_tick"]) - 1, "camera endpoints")
    require(np.all(np.diff(steps) > 0), "camera step order")
    views = media["camera_names"]
    max_rigid = max_focal = 0.0
    first, motion = {}, {}
    for i, frame in enumerate(frames):
        step = frame["control_step"]
        require(frame["frame"] == i and frame["physics_step"] == states["physics_tick"][step], f"frame clock at {i}")
        require(abs(frame["sim_time_s"] - states["physical_time_s"][step]) < 1e-6, f"frame time at {i}")
        require(set(frame["calibration"]) == set(views), f"missing calibration at {i}")
        for name in views:
            cal = frame["calibration"][name]
            pose = np.array(cal["cam2world_gl"])
            rotation = pose[:3, :3]
            require(np.isfinite(pose).all() and np.allclose(pose[3], [0, 0, 0, 1], atol=1e-12, rtol=0), name)
            rigid = max(np.max(abs(rotation.T @ rotation - np.eye(3))), abs(np.linalg.det(rotation) - 1))
            max_rigid = max(max_rigid, float(rigid))
            spec = media["camera_specs"][name]
            width, height = cal["image_size"]
            require(
                np.array_equal([width, height], np.array(spec["resolution"]) * media["image_scale"]),
                f"image size for {name}",
            )
            focal = height / (2 * np.tan(np.deg2rad(spec["fov_y_deg"]) / 2))
            ideal = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
            intrinsic = np.array(cal["intrinsic_cv"])
            require(np.isfinite(intrinsic).all(), f"invalid intrinsics for {name}")
            max_focal = max(max_focal, float(np.max(abs(intrinsic - ideal))))
            motion[name] = float(np.max(abs(pose - first.setdefault(name, pose))))
    require(max_rigid < 1e-9 and max_focal < 1e-3, "camera calibration residuals")
    for name in views:
        video = capture / media["rgb_streams"][name]
        count = subprocess.check_output(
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
                str(video),
            ]
        )
        require(int(count) == len(frames), f"video length for {name}")
    return dict(
        camera_frames_per_view=len(frames),
        views=views,
        calibration_max_rigid_error=max_rigid,
        calibration_max_focal_error_px=max_focal,
        calibration_first_to_last_pose_max_delta=motion,
        recorded_camera_modalities=media["recorded_camera_modalities"],
        recorded_tactile_channels=media["recorded_tactile_channels"],
    )


def audit_contacts(capture, result):
    scene = read(capture / "scene.json")
    source = capture / "contact_wrenches.jsonl.gz"
    # The recorder writes compact JSON. Check the clock on every row and independently
    # decode a sample of the large arrays to validate their streamed counts.
    clock = re.compile(rb'^\{"epoch":0,"solver_substep":(\d+),"sim_time_s":([^,]+),')
    normal = anchors = patches = active = verified = count = 0
    worst = 0.0
    with gzip.open(source, "rb") as stream:
        header = orjson.loads(next(stream))
        dt = header["dt_s"]
        require(abs(dt - scene["physics_dt"] / scene["solver_substeps"]) < 1e-15, "physics timestep")
        for count, line in enumerate(stream, 1):
            found = clock.match(line)
            require(found and int(found[1]) == count, f"solver clock at {count}")
            worst = max(worst, abs(float(found[2]) - dt * count))
            points = line.count(b'"normal":')
            friction = line.count(b'"position_m":') - points
            groups = line.count(b'"normal_contacts":')
            require(friction >= 0, f"invalid friction count at {count}")
            normal += points
            anchors += friction
            patches += groups
            active += bool(points or friction)
            if count == 1 or count % 1000 == 0:
                contacts = orjson.loads(line)["contacts"]
                require(points == sum(len(c["normal_contacts"]) for c in contacts), "normal count")
                require(friction == sum(len(c["patch_friction_anchors"]) for c in contacts), "anchor count")
                require(groups == len(contacts), "patch count")
                verified += 1
    require(count == result["physics_steps"] * scene["solver_substeps"], "incomplete contact stream")
    require(worst < 1e-5 and abs(count * dt - result["sim_time_s"]) < 1e-5, "solver time drift")
    return dict(
        solver_steps=count,
        solver_dt_s=dt,
        maximum_clock_error_s=worst,
        contact_patches=patches,
        normal_points=normal,
        friction_anchors=anchors,
        contact_active_steps=active,
        independently_parsed_sample_rows=verified,
        wrench_file_bytes=source.stat().st_size,
        wrench_sha256=sha256(source),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    capture, reference = args.capture, args.reference
    result = read(capture / "result.json")
    comparison = read(reference / "result.json")
    digest = sha256(capture / "submitted.npz")
    for source in (result, comparison):
        require(
            source["from_home"] and source["seed"] == 0 and source["source_checkpoint"] == 0,
            "expected a released seed-zero episode",
        )
        require(source["input_sha256"] == digest and source["grade"] == 1, "action or grade mismatch")
    errors, states = audit_states(capture, reference, result["executed_rows"])
    receipt = dict(
        input_sha256=digest,
        grade=result["grade"],
        controls=result["executed_rows"],
        maximum_control_state_error=errors,
        reference=reference.name,
    )
    receipt.update(audit_cameras(capture, read(capture / "media.json"), states))
    receipt.update(audit_contacts(capture, result))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
