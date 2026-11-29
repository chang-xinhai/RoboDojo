"""Capture PhysX task RGB views using the release camera rig and physical simulation time."""

from contextlib import ExitStack
import json
import math
from pathlib import Path


def reference_stride(control_hz, input_rows):
    """Use the same step grid as the native reference recorder (including reset and terminal)."""
    if control_hz <= 0 or input_rows < 1:
        raise ValueError("Reference control frequency and input row count must be positive")
    return max(1, round(control_hz / 5), math.ceil(input_rows / 720))


class PhysXRecorder:
    def __init__(self, task, output_dir, fps=12, scale=0.5):
        from scripts.roboarc_lite.media.rtx_recorder import RTXRecorder

        self.task = task
        self.output = Path(output_dir)
        self.fps = fps
        self.scale = scale
        self.stack = ExitStack()
        description = task.describe()
        self.spec = description["cameras"]
        self.closed = False
        try:
            if "rtx_tone_mapping" in description:
                import carb.settings

                settings = carb.settings.get_settings()
                path = "/rtx/post/tonemap/op"
                self.stack.callback(settings.set_int, path, settings.get_as_int(path))
                settings.set_int(path, int(description["rtx_tone_mapping"]))
            self.rgb = RTXRecorder(task.stage, self.spec, self.output, fps, self.stack, scale)
        except BaseException:
            self.stack.close()
            raise

    def capture(self, obs):
        """Append calibrated views at the time supplied by the task's observation."""
        import omni.physx

        step = int(obs["step"])
        before = self.rgb.physics_elapsed
        adapter_publishes_geometry = callable(getattr(getattr(self.task, "adapter", None), "sync_render", None))
        if step == 0 or adapter_publishes_geometry:
            if hasattr(self.task, "sync_render"):
                self.task.sync_render()
            else:
                robot = getattr(self.task, "robot", None)
                views = getattr(robot, "simview", None)
                if views is not None:
                    views.update_articulations_kinematic()
                omni.physx.get_physx_interface().update_transformations(True, True)
                if hasattr(self.task, "render"):
                    self.task.render()

        def validate(metadata):
            if self.task.__class__.__name__ == "buzz_wire_3d" and "wrist" in metadata:
                from src.buzz_wire_capture.sensors import check_wrist_pose

                check_wrist_pose(obs, self.spec["wrist"], metadata["wrist"])

        # Some standalone engines expose only the timestamp and public control step.
        physical_step = obs.get("physics_step", obs.get("physics_steps"))
        row = self.rgb.record(step, physical_step, obs["sim_time"], validate)
        if abs(self.rgb.physics_elapsed - before) > 1e-9:
            raise RuntimeError("Publishing poses or capturing RGB advanced physical time")
        return row

    def close(self):
        if self.closed:
            return
        self.stack.close()
        self.closed = True
        manifest = dict(
            schema=1,
            backend="Isaac Sim RTX",
            recorded_camera_modalities=["rgb"],
            recorded_tactile_channels=[],
            frame_clock="target simulation time supplied at the observation boundary",
            camera_names=list(self.spec),
            rgb_streams={name: name + ".mp4" for name in self.spec},
            camera_specs=self.spec,
            image_scale=self.scale,
            preview_fps=self.fps,
            image_frames_per_camera=self.rgb.count,
            zero_time_render_retries=self.rgb.total_render_retries,
            frame_index="camera_frames.jsonl",
        )
        temporary = self.output / "media.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")
        temporary.replace(self.output / "media.json")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
