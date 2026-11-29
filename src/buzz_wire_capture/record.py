"""Persist synchronized per-control-step and per-camera-frame episode data."""

import json
from pathlib import Path
import subprocess

import h5py
import numpy as np


def plain(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(x) for x in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def dumps(value):
    return json.dumps(plain(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class EpisodeRecorder:
    def __init__(self, output, camera_fps):
        self.output = Path(output)
        self.camera_fps = camera_fps
        self.h5 = h5py.File(self.output / "sensors.h5", "x")
        self.trace = (self.output / "trajectory.jsonl").open("x", buffering=1)
        self.frames = (self.output / "frames.jsonl").open("x", buffering=1)
        self.videos = {}
        self.nframe = 0

    def row(self, observation, raw_action, applied_action, decision, contacts, requested_joints=None):
        self.trace.write(
            dumps(
                dict(
                    step=observation["step"],
                    sim_time=observation["sim_time"],
                    observation=observation,
                    action=raw_action,
                    applied_action=applied_action,
                    decision=decision,
                    contacts=contacts,
                    requested_joint_targets=requested_joints,
                )
            )
            + "\n"
        )

    def _append(self, path, block):
        value = np.ascontiguousarray(block)
        if path not in self.h5:
            shape = (0,) + value.shape
            self.h5.create_dataset(
                path,
                shape=shape,
                maxshape=(None,) + value.shape,
                chunks=(1,) + value.shape,
                dtype=value.dtype,
                compression="lzf",
                shuffle=value.dtype.itemsize > 1,
            )
        data = self.h5[path]
        data.resize(self.nframe + 1, axis=0)
        data[self.nframe] = value

    def frame(self, obs, images, metadata):
        self._append("step", np.asarray([obs["step"]], dtype=np.int64))
        self._append("sim_time_s", np.asarray([obs["sim_time"]], dtype=np.float64))
        self.frames.write(
            dumps(dict(index=self.nframe, step=obs["step"], sim_time=obs["sim_time"], cameras=metadata)) + "\n"
        )
        for name, modalities in images.items():
            for kind, value in modalities.items():
                self._append(f"{name}/{kind}", value)
            rgb = np.ascontiguousarray(modalities["rgb"])
            if self.nframe == 0:
                from PIL import Image

                Image.fromarray(rgb).save(self.output / (name.replace("/", "_") + "_reset.png"))
            if name not in self.videos:
                height, width = rgb.shape[:2]
                output = self.output / (name.replace("/", "_") + ".mp4")
                self.videos[name] = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        f"{width}x{height}",
                        "-framerate",
                        str(self.camera_fps),
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "2",
                        "-filter_threads",
                        "1",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "19",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(output),
                    ],
                    stdin=subprocess.PIPE,
                )
            self.videos[name].stdin.write(rgb.tobytes())
        self.nframe += 1
        self.h5.flush()

    def close(self):
        for writer in self.videos.values():
            writer.stdin.close()
        failed = [name for name, writer in self.videos.items() if writer.wait() != 0]
        self.h5.close()
        self.frames.close()
        self.trace.close()
        if failed:
            raise RuntimeError(f"Video encoder failed for {failed}")
