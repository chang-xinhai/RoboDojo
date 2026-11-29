"""Stream actual RTX RGB views with a shared, physically measured frame clock."""

import json
from pathlib import Path
import subprocess
import time

import numpy as np


class RGBWriter:
    def __init__(self, filename, size, fps):
        self.size = tuple(size)
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{size[0]}x{size[1]}",
                "-framerate",
                str(fps),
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
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(filename),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, image):
        if image.shape != (self.size[1], self.size[0], 3) or image.dtype != np.uint8:
            raise ValueError(f"Unexpected RGB buffer {image.shape} / {image.dtype}")
        self.process.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError("ffmpeg failed to encode the RGB recording")


class RTXRecorder:
    def __init__(self, stage, cameras, output, fps, stack, scale=0.5):
        import omni.physx
        import omni.replicator.core as rep

        from src.buzz_wire_capture.sensors import _camera

        self.rep = rep
        self.physics_elapsed = 0.0

        def observe_dt(dt):
            self.physics_elapsed += float(dt)

        self._subscription = omni.physx.get_physx_interface().subscribe_physics_on_step_events(observe_dt, False, 0)
        stack.callback(self._release_clock)
        if not 0 < scale <= 1 or fps <= 0 or not cameras:
            raise ValueError("A nonempty camera rig, positive FPS and scale in (0, 1] are required")
        output = Path(output)
        output.mkdir(exist_ok=True, parents=True)
        self.frames = stack.enter_context((output / "camera_frames.jsonl").open("x", buffering=1))
        self.count = 0
        self.total_render_retries = 0
        self.last_time = self.last_step = None
        self.streams = {}
        rep.orchestrator.set_capture_on_play(False)
        for name, spec in cameras.items():
            size = [max(2, 2 * round(scale * dim / 2)) for dim in spec["resolution"]]
            path = (spec.get("parent_path") or "/World") + "/ReferenceRGB_" + name
            camera = _camera(
                stage,
                path,
                spec["position"],
                spec["target"],
                spec["up"],
                *size,
                spec["fov_y_deg"],
                (spec.get("near", 0.01), spec.get("far", 5.0)),
            )
            product = rep.create.render_product(str(camera.GetPath()), tuple(size))
            stack.callback(product.destroy)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            params = rep.AnnotatorRegistry.get_annotator("camera_params")
            for annotator in (rgb, params):
                annotator.attach([product])
            encoder = RGBWriter(output / (name + ".mp4"), size, fps)
            stack.callback(encoder.close)
            self.streams[name] = (rgb, params, encoder)

    def _release_clock(self):
        self._subscription = None

    def record(self, step, physics_step, sim_time_s, validate=None):
        """Save the current RTX views and their physical timestamp exactly once."""
        if self.last_time is not None and (
            sim_time_s < self.last_time
            or step < self.last_step
            or (sim_time_s == self.last_time and step != self.last_step)
        ):
            raise ValueError("Frame timestamps and steps must remain ordered")
        metadata = self.capture()
        if validate is not None:
            validate(metadata)
        for spec in metadata.values():
            spec["cam2world_gl"] = spec["cam2world_gl"].tolist()
        row = dict(
            frame=self.count,
            control_step=int(step),
            physics_step=None if physics_step is None else int(physics_step),
            sim_time_s=float(sim_time_s),
            calibration=metadata,
            zero_time_render_attempts=self.last_render_attempts,
        )
        self.frames.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self.last_time, self.last_step = sim_time_s, step
        self.count += 1
        return row

    def capture(self):
        before = self.physics_elapsed
        attempts = 24 if self.count == 0 else 4
        started = time.monotonic()
        for attempt in range(1, attempts + 1):
            self.rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False, wait_for_render=True)
            if abs(self.physics_elapsed - before) > 1e-9:
                raise RuntimeError("RGB capture advanced the physics clock")
            images = {}
            metadata = {}
            pending = {}
            for name, (rgb, camera, video) in self.streams.items():
                rgba = np.asarray(rgb.get_data(device="cpu"))
                width, height = video.size
                if rgba.dtype != np.uint8 or rgba.shape not in ((height, width, 3), (height, width, 4)):
                    pending[name] = f"RGB {rgba.shape} / {rgba.dtype}"
                    continue
                params = camera.get_data(device="cpu")
                keys = ("cameraViewTransform", "renderProductResolution", "cameraFocalLength", "cameraAperture")
                if not isinstance(params, dict) or any(k not in params for k in keys):
                    pending[name] = "camera parameters unavailable"
                    continue
                if (
                    tuple(params["renderProductResolution"]) != video.size
                    or np.size(params["cameraViewTransform"]) != 16
                ):
                    pending[name] = "camera parameters incomplete"
                    continue
                view = np.asarray(params["cameraViewTransform"]).reshape(4, 4).T
                focal = np.array([width, height]) * params["cameraFocalLength"] / np.asarray(params["cameraAperture"])
                metadata[name] = {
                    "cam2world_gl": np.linalg.inv(view),
                    "intrinsic_cv": [[float(focal[0]), 0, width / 2], [0, float(focal[1]), height / 2], [0, 0, 1]],
                    "image_size": [width, height],
                }
                images[name] = rgba[..., :3]
            if not pending:
                for name, (_, _, video) in self.streams.items():
                    video.write(images[name])
                self.last_render_attempts = attempt
                self.total_render_retries += attempt - 1
                return metadata
            if attempt in (1, 4, 12):
                print(
                    f"RTX frame {self.count} awaiting cameras: {pending} (zero-time render attempt {attempt})",
                    flush=True,
                )
            # A single cold driver compilation may take longer than the polling window.
            if attempt >= 3 and time.monotonic() - started >= 120:
                break
            time.sleep(0.05)
        raise RuntimeError(
            f"RTX could not produce the complete rig after {attempt} zero-time renders at frame {self.count}: {pending}"
        )
