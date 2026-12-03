"""Run the two official IKEA verifier processes and the official third video replay."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


TASKS = ("ikea365", "kyrre", "stegesund", "svallet")
IMAGE = ("ghcr.io/mll-lab-nu/roboarc-ikea@"
         "sha256:2c56d9226aaf97a325b610d464a1cd81e87db1a6285e923539397f493e21136b")
CONFIG_SHA = "sha256:9f9cbab8aa74f858b22ac1144162aad9f1b1e5b927f90f6f8251130f36d73868"


def task_name(value):
    name = value.removeprefix("roboarc-").removeprefix("ikea-").removesuffix("-i00")
    if name not in TASKS:
        raise argparse.ArgumentTypeError(f"Unknown IKEA task {value!r}. Choices are {', '.join(TASKS)}.")
    return name


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def release_limits(tests):
    line = next(line for line in (tests / "test.sh").read_text().splitlines()
                if line.lstrip().startswith("python /tests/grade.py "))
    limits = []
    for flag in ("repeat", "max-rows", "budget-s"):
        match = re.search(rf"(?:^|\s)--{flag}\s+(\d+)(?:\s|$)", line)
        if not match:
            raise ValueError(f"Cannot find the published {flag} for {tests}")
        limits.extend(("--" + flag, match.group(1)))
    return limits


def grade(name, task, out, binding, submitted=None):
    tests = task / "tests"
    if binding["image"]["id"] != CONFIG_SHA:
        raise ValueError("The published IKEA compiler image differs from this runner's pinned manifest")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Native replay needs an empty output directory: {out}")
    trajectory = task / "solution/trajectory.npz"
    origin = "official_reference"
    if submitted is not None:
        trajectory = out / "submitted.npz"
        shutil.copyfile(submitted, trajectory)
        origin = "specified_trajectory"
    limits = release_limits(tests)
    launch = dict(task_id=f"roboarc-ikea-{name}-i00", seed=0, source_image=IMAGE,
                  source=origin, source_binding_config_sha=CONFIG_SHA, trajectory=str(trajectory),
                  trajectory_sha256=sha(trajectory), grader_sha256=sha(tests / "grade.py"))
    results = out / "verifier"
    results.mkdir()
    cmd = ["docker", "run", "--rm", "--network=none", "--shm-size", "1g",
           "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-e", "MUJOCO_GL=osmesa", "-e", "PYOPENGL_PLATFORM=osmesa",
           "-e", "LP_NUM_THREADS=2", "-e", "OPENBLAS_NUM_THREADS=1",
           "-v", f"{tests}:/tests:ro", "-v", f"{trajectory}:/app/output/trajectory.npz:ro",
           "-v", f"{results}:/logs/verifier", IMAGE, "python", "/tests/grade.py",
           "--task", name, "--binding", "/tests/runtime_binding.json",
           "--traj", "/app/output/trajectory.npz", *limits]
    launch["argv"] = cmd
    save(out / "launch.json", launch)
    with (out / "launcher.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def index(name, task, out, binding):
    verifier = out / "verifier"
    verdict = read(verifier / "verdict.json")
    reward = read(verifier / "reward.json")
    if not reward.get("video_rendered"):
        raise RuntimeError(f"The official verdict is available in {verifier}, but the official video did not finish")
    movie = read(verifier / "replay.json")
    launch = read(out / "launch.json")
    task_id = f"roboarc-ikea-{name}-i00"
    origin = launch.get("source", "official_reference")
    trajectory = out / "submitted.npz" if origin == "specified_trajectory" else task / "solution/trajectory.npz"
    source_sha = sha(trajectory)
    if movie["task"] != name or launch["task_id"] != task_id or launch["trajectory_sha256"] != source_sha:
        raise ValueError("The video, launch and given checkout refer to different tasks or actions")
    runs = verdict["evidence"]["replays"]
    if len(runs) != 2 or any(r["initial_state_sha"] != binding["initial_state_sha256"] for r in runs):
        raise ValueError("The verifier did not record two replays from the release-bound initial state")
    frames = movie["frames"]
    video = verifier / "replay.mp4"
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)], text=True)
    rows, hold, stride = movie["rows"], movie["settle_rows"], movie["stride_rows"]
    last = rows + hold
    grid = [0, *range(stride, last + 1, stride), last]
    if len(grid) != frames or int(probe.strip()) != frames:
        raise ValueError("Decoded RGB frames disagree with the release camera time grid")
    dt, substeps = binding["timestep"], binding["substeps"]
    temporary = out / "frames.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "control_step", "physics_step", "sim_time_s"))
        for idx, tick in enumerate(grid):
            writer.writerow((idx, tick, tick * substeps, tick * (substeps * dt)))
    temporary.replace(out / "frames.csv")
    published = out / "reference.mp4"
    digest = sha(video)
    if published.exists():
        if sha(published) != digest:
            raise ValueError(f"Existing video at {published} differs from the official replay")
    else:
        try:
            os.link(video, published)
        except OSError:
            shutil.copyfile(video, published)
    width, height = movie["size"]
    end = [r["state_sha"] for r in runs]
    manifest = dict(task_id=task_id, source=origin, physics_backend=f"Release-container MuJoCo {binding['runtime']['mujoco']}",
        visual_renderer="MuJoCo OSMesa", task_scene_digest=binding["scene_digest"], trajectory_sha256=source_sha,
        source_image=launch["source_image"], source_initial_state_sha256=binding["initial_state_sha256"],
        video="reference.mp4", video_sha256=digest, frames=frames, frame_count=frames, fps=movie["fps"],
        recorded_camera_modalities=["rgb"], recorded_tactile_channels=[],
        frame_clock="elapsed time computed from the release renderer's control indices and fixed physics step",
        camera_names=["assembly"], tiles_xywh={"assembly":[0,0,width,height]}, frame_map="frames.csv",
        official_camera=read(task / "tests/video_view.json"), control_frequency_hz=1 / (substeps * dt),
        action_rows=rows, physics_substeps_per_control=substeps, settle_rows=hold,
        source_verdict=verdict["success"], official_verifier="verifier/verdict.json",
        measured_replay_end_state_sha256=end, measured_settled_state_sha256=[r["settled_sha"] for r in runs],
        rendered_end_state_sha256=movie["end_state_sha"], replays_match_video=all(x == movie["end_state_sha"] for x in end))
    save(out / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, type=task_name)
    parser.add_argument("--roboarc", required=True, type=Path, help="Original RoboARC checkout containing tasks/")
    parser.add_argument("--out", required=True, type=Path, help="Fresh result directory for one task")
    parser.add_argument("--index-only", action="store_true", help="Validate and publish an existing official run")
    parser.add_argument("--trajectory", type=Path, help="Submitted IKEA controls accepted by the released verifier")
    args = parser.parse_args()
    if args.trajectory is not None and args.index_only:
        parser.error("--index-only reads the input saved with the existing run")
    out = args.out.resolve()
    task = args.roboarc.resolve() / "tasks" / f"roboarc-ikea-{args.task}-i00-privileged"
    binding = read(task / "tests/runtime_binding.json")
    if not args.index_only:
        grade(args.task, task, out, binding, args.trajectory)
    print(json.dumps(index(args.task, task, out, binding)))


if __name__ == "__main__":
    main()
