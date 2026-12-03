"""Run a shipped puzzle verifier and film its second replay with the source camera rig."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import roboarc
from roboarc.references import hash_matches, reference_record
from roboarc.render_mujoco import Raster, fovy_from_intrinsics

import mujoco
import numpy as np
from PIL import Image


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=json_value) + "\n")
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ReferenceMovie:
    def __init__(self, output, renderer, rows):
        self.output = output
        self.renderer = renderer
        self.rows = rows
        self.raster = None
        self.encoder = None
        self.last = -1
        self.frames = 0
        self.finished = False
        self.gl_renderer = None

    def start(self, session):
        if self.renderer == "nyx":
            minimum = int(os.environ.get("NATIVE_GPU_MIN_FREE_MIB", "0"))
            while minimum:
                free = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                                                "--format=csv,noheader,nounits"], text=True)
                if int(free.strip()) >= minimum:
                    break
                print(f"Waiting to initialize Nyx ({free.strip()} MiB free, {minimum} MiB requested)", flush=True)
                time.sleep(12)
        world = session.env._world
        self.entity_roots = {name: entity.base_link.idx for name, entity in world.entities.items()
                             if name not in {"robot", "table", "ground", "floor", "plane"}
                             and name not in world._cloths and name not in world._ropes}
        self.names = list(session._camera_contract())
        if not self.names:
            raise ValueError("The source robot has no camera rig")
        self.stride = max(1, round(session.control_hz / 5), math.ceil(self.rows / 720))
        columns = 2 if len(self.names) == 4 else min(3, len(self.names))
        self.size = (424 * columns, 240 * math.ceil(len(self.names) / columns))
        self.tiles = {
            name: [424 * (i % columns), 240 * (i // columns), 424, 240]
            for i, name in enumerate(self.names)
        }
        self.frame_file = (self.output / "frames.csv").open("w", newline="")
        self.frames_csv = csv.writer(self.frame_file)
        self.frames_csv.writerow(["frame", "control_step", "physics_step", "sim_time_s"])
        self.samples_file = (self.output / "states.jsonl").open("w")
        if self.renderer == "mujoco":
            self.raster = Raster(session.env._world.model, 424, 240)
            from OpenGL import GL
            name = GL.glGetString(GL.GL_RENDERER)
            self.gl_renderer = name.decode() if name else None
        self.encoder = subprocess.Popen([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{self.size[0]}x{self.size[1]}",
            "-framerate", "12", "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "1", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.output / "reference.partial.mp4"),
        ], stdin=subprocess.PIPE)
        self.capture(session)

    def camera_images(self, session):
        if self.renderer == "nyx":
            frame = session.env.sensor_frame(depth=False)
            return {
                name: Image.fromarray(np.asarray(frame.rgb[name])[..., :3]).resize((424, 240), Image.Resampling.LANCZOS)
                for name in self.names
            }
        self.raster.update(session.env._world.data)
        images = {}
        for name, info in session.camera_info(self.names).items():
            fovy = fovy_from_intrinsics(info["intrinsic_cv"], info["image_size"][1])
            rgb, _ = self.raster.render(info["cam2world_gl"], fovy, (424, 240), clip=info["depth_range_m"])
            images[name] = Image.fromarray(rgb)
        return images

    def capture(self, session):
        if self.last == session.n_steps:
            return
        sheet = Image.new("RGB", self.size)
        for name, image in self.camera_images(session).items():
            sheet.paste(image, tuple(self.tiles[name][:2]))
        self.encoder.stdin.write(sheet.tobytes())
        self.frames_csv.writerow([self.frames, session.n_steps, session.physics_steps, session.sim_time_s])
        state = {
            "frame": self.frames, "control_step": session.n_steps, "physics_step": session.physics_steps,
            "sim_time_s": session.sim_time_s, "joints": session.joint_positions(),
            "applied_action": session.hold_action(), "reason": session.env._task.result.reason,
            "progress": float(session._reward), "success": session.success(), "episode_end": session.episode_end,
        }
        world = session.env._world
        state["body_poses_wxyz"] = {name: np.r_[world.data.xpos[i], world.data.xquat[i]]
                                    for name, i in self.entity_roots.items()}
        manager = world._grasp_manager
        if manager is not None:
            state["grasp_bindings"] = {hand: info["binding"]["target"] if info["binding"] else None
                                       for hand, info in manager.hands.items()}
        self.samples_file.write(json.dumps(state, default=json_value, allow_nan=False) + "\n")
        if self.frames % 16 == 0:
            self.frame_file.flush()
            self.samples_file.flush()
        self.last = session.n_steps
        self.frames += 1

    def stop(self, session):
        if self.finished:
            return
        self.capture(session)
        self.encoder.stdin.close()
        if self.encoder.wait():
            raise RuntimeError("ffmpeg failed")
        self.frame_file.close()
        self.samples_file.close()
        if self.raster:
            self.raster.close()
        (self.output / "reference.partial.mp4").replace(self.output / "reference.mp4")
        self.status = session.status()
        self.goal = {"reason": session.env._task.result.reason, "metrics": session.env._task.result.metrics}
        self.clock = session.control_hz
        self.layout = list(session.action_layout)
        save(self.output / "camera_info_terminal.json", session.camera_info(self.names))
        self.finished = True

    def install(self, session_class):
        movie = self

        def begin(session):
            if session.n_steps % 512 == 0:
                save(movie.output / "progress.json", {"grading_replay": 2 if session._video else 1,
                     "completed_control_steps": session.n_steps, "sim_time_s": session.sim_time_s})
            # Session.step calls this even before video capture is armed.
            if session._video is not None and movie.encoder is None:
                movie.start(session)

        def sample(session):
            if session.n_steps % movie.stride == 0 or session.episode_end:
                movie.capture(session)

        def stop(session):
            if session._video is None:
                return None
            session._video = None
            movie.stop(session)
            (movie.output / "grade/replay.mp4").symlink_to("../reference.mp4")
            return str(movie.output / "reference.mp4")

        # The original verifier controls reset, stepping, strict predicates, contact review and grading.
        session_class._video_begin = begin
        session_class._video_add = sample
        session_class.stop_video = stop


def preview(movie, tools, task, actions, provenance):
    session = tools.Session(task.name, instance="/app/instance.json", strict=True)
    try:
        session.reset()
        movie.start(session)
        for action in actions:
            ended = session.step(action)
            if session.n_steps % movie.stride == 0 or ended:
                movie.capture(session)
            if ended:
                break
        movie.stop(session)
        save(movie.output / "preview.json", {
            "task_id": task.id, "renderer": movie.renderer, "frames": movie.frames,
            "camera_names": movie.names, "tiles_xywh": movie.tiles,
            **provenance,
            "steps": session.n_steps, "sim_time_s": session.sim_time_s,
        })
    finally:
        session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--renderer", choices=["mujoco", "nyx"], required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--reference-mode", choices=("privileged", "standard"), default="privileged")
    inputs.add_argument("--trajectory", type=Path, help="Path to a submitted trajectory mounted in the container")
    parser.add_argument("--preview", type=int, metavar="ACTIONS", help="short camera check before full grading")
    args = parser.parse_args()
    if args.preview is not None and args.preview < 1:
        parser.error("--preview requires at least one action")
    out = Path("/out")
    task = roboarc.resolve(args.task)
    if args.trajectory is not None:
        # Hash and grade the same snapshot even if the host replaces or rewrites its archive.
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "trajectory.npz"
            shutil.copyfile(args.trajectory, archive)
            return run(args, out, task, archive, {
                "source": "specified_trajectory",
                "input_trajectory": str(args.trajectory),
                "input_sha256": sha256(archive),
            })
    if not task.reference or not Path(task.reference).is_file():
        save(out / "manifest.json", {"task_id": task.id, "state": "no_published_reference", "reference": task.reference})
        return
    reference = reference_record(task.id)
    if not reference["sha256_ok"]:
        raise ValueError("Privileged trajectory differs from its official pin")
    archive = Path(task.reference)
    if args.reference_mode == "standard":
        archive = archive.with_name("standard.npz")
        release = Path(os.environ["ROBOARC_REPO"]) / "scripts/roboarc/release.json"
        published = json.loads(release.read_text())["bases"][task.base]["evidence"]["standard"]
        actual = sha256(archive)
        if actual != published["trajectory_sha256"]:
            raise ValueError("Standard trajectory differs from its official pin")
        end_hash = task.reference_end_hash if actual == reference["sha256"] else published.get("end_state")
        reference = dict(task=task.id, reference=str(archive), sha256=actual,
                         manifest_sha256=published["trajectory_sha256"], sha256_ok=True, end_hash=end_hash)
    return run(args, out, task, archive, {
        "source": "official_reference",
        "reference": reference,
        "reference_mode": args.reference_mode,
    })


def run(args, out, task, archive, provenance):
    (out / "grade").mkdir(exist_ok=True)
    os.environ["RCB_VERIFIER_LOG_DIR"] = str(out / "grade")
    tests = Path(task.task_dirs["privileged"]) / "tests"
    sys.path.insert(0, str(tests))
    import rcb_topogym as tools
    instance = json.loads(Path("/app/instance.json").read_text())
    try:
        actions, _ = tools.load_trajectory(archive, task.name, instance["action_dim"], layout=instance["action_layout"])
    except tools.InvalidTrajectory:
        if args.preview is not None:
            raise
        # Let the original grader write its submission error and reward.
        rows = None
    else:
        rows = len(actions)
    movie = ReferenceMovie(out, args.renderer, rows or 0)
    if args.preview is not None:
        preview(movie, tools, task, actions[:args.preview], {
            "input_archive": provenance.get("input_trajectory", str(archive)),
            "input_sha256": provenance["input_sha256"] if "input_sha256" in provenance else provenance["reference"]["sha256"],
        })
        return
    movie.install(tools.Session)
    source = tests / "grade.py"
    spec = importlib.util.spec_from_file_location("official_grade", source)
    grade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grade)
    sys.argv = [str(source), "--family", task.name, "--instance", "/app/instance.json",
                "--traj", str(archive), "--repeat", "2"]
    code = grade.main()
    reward = json.loads((out / "grade/reward.json").read_text())
    result = {
        "task_id": task.id, "family": task.family, "suite": task.suite, "seed": 0, "robot": task.robot,
        **provenance, "input_rows": rows,
        "execution_protocol": "strict trajectory verifier", "physics": "official MuJoCo " + mujoco.__version__,
        "renderer": args.renderer, "image": os.environ.get("OFFICIAL_IMAGE"),
        "source_revision": os.environ.get("SOURCE_REVISION"), "verifier_sha256": sha256(source),
        "official_reward": reward, "complete": movie.finished,
        "state": "complete" if movie.finished else "official_verifier_error",
        "verdict": "grade/verdict.json", "video": "reference.mp4" if movie.finished else None,
    }
    if movie.finished:
        result.update(
            recorded_camera_modalities=["rgb"], recorded_tactile_channels=[],
            frame_clock="native session simulation clock at the observation boundary",
            frames=movie.frames, control_hz=movie.clock, video_fps=12, stride_control_steps=movie.stride,
            camera_names=movie.names, tiles_xywh=movie.tiles, frame_map="frames.csv", sampled_state="states.jsonl",
            action_layout=movie.layout, gl_renderer=movie.gl_renderer, final_status=movie.status,
            final_task_predicate=movie.goal,
            video_sha256=sha256(out / "reference.mp4"),
        )
        if "reference" in provenance:
            result["reference_end_hash_matches"] = hash_matches(movie.status["state_sha"], provenance["reference"]["end_hash"])
    save(out / "manifest.json", result)
    print("NATIVE_RESULT", task.id, reward, flush=True)
    if code or not movie.finished:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
