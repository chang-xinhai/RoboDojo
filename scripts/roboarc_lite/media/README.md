# RoboARC-Lite reference video

Use the same published action archive, instance and seed in the native and Isaac physics engines. Each engine owns its robot, scene, task dynamics and terminal state. Video encoding uses a preview frame rate. The simulation timestamps in the frame indices determine the physical time of every image.

## Isaac capture

Create the recorder after resetting the task, with Isaac Sim and RTX initialized and rendering enabled. The task exposes its USD stage and a camera dictionary via `task.describe()["cameras"]`. Each camera needs its source name, position, target, up, vertical field of view in degrees, and image resolution in pixels. A moving camera uses its USD rigid-body path as `parent_path` and local position vectors. Static cameras use world coordinates. Supply the source near and far clip planes in metres.

```python
from scripts.roboarc_lite.media.capture import PhysXRecorder, reference_stride

obs = task.reset()
stride = reference_stride(control_hz, len(actions))
with PhysXRecorder(task, output_dir, fps=12, scale=0.5) as recorder:
    recorder.capture(obs)
    for control_step, action in enumerate(actions, start=1):
        obs = task.step(action)
        end = obs["status"] != "running" or control_step == len(actions)
        if control_step % stride == 0 or end:
            recorder.capture(obs)
        if end:
            break
```

The puzzle sampler saves the reset, regular control steps, and the final measured state. IKEA uses the official reference sampling grid including its terminal hold, `fps=25` and `scale=1`. `camera_frames.jsonl` stores control step, physics step when available, raw simulator time, and the independently measured intrinsic and world extrinsic matrix of each RTX camera. One H.264 stream is written per camera. A PhysX callback verifies every render preserves the physics clock. After closing the encoders the recorder publishes `media.json`.

## Paired output

From the checkout, run

```sh
python scripts/roboarc_lite/media/index_media.py /path/to/roboarc-lite-experiment
```

Use `--watch` while independent source and target runs are completing. The native run supplies `native/<full-task-id>/manifest.json`, a tiled `reference.mp4` and `frames.csv`. The Isaac run supplies `isaac/<paper-alias>/media.json`, per-camera videos, `camera_frames.jsonl`, and its action provenance and terminal result. The standalone Buzz Wire run writes those files under `media/buzz-wire-3d-02-i01/isaac-reference/`. Both archives must match the published action SHA-256 and use the same camera names. The index reads the experiment’s `scope/lite_manifest.json` when supplied, otherwise it uses `scripts/roboarc_lite/lite.json` from the checkout. If either official run is replaced or withdrawn, the index withdraws its current comparison link and retains earlier versions in `media/pair-runs/`.

`media/paired/<paper-alias>/` contains `full.mp4`, which shows every recorded frame on both timelines. An ended side shows its actual end time and grade. A missing interior sample uses an empty labelled panel. `timeline.csv` marks each measured, ended and unsampled panel. The strict common-clock movie and map are `paired.mp4` and `alignment.csv`. Both movie paths refer to one file when all timestamps match. A midpoint poster and decoded input/output evidence are saved as `poster.jpg` and `audit.json`. The compositor joins elapsed simulator times anchored at each recorded step zero within 10 µs and preserves both original timestamps. Unmatched indices and individual terminal times are recorded in the audit. The audit also records the decoded frame count, dimensions and SHA-256 of each input movie, camera motion and low-contrast counts over paired frames, and the two actual terminal results when supplied by the runners. `axes.json` gives per-axis measured state errors in radians or metres on the common frame grid, and compares post-guard command targets when both engines archived them. Missing state or applied-command channels are marked unavailable. `media/index.json` lists the coverage of all official tasks, including runs pending a counterpart.
