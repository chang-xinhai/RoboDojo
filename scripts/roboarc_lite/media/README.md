# RoboARC-Lite reference video

Use the same published action archive, instance and seed in the native and Isaac physics engines. Each engine owns its robot, scene, task dynamics and terminal state. Video encoding uses a preview frame rate. The simulation timestamps in the frame indices determine the physical time of every image.

The standalone RTX recorder `render_reference.py` accepts an explicit trajectory. Its manifest records the input SHA-256. A match against the scene and seed's privileged reference, or a distinct released standard reference for a seed-zero Lite puzzle, is labelled `official_reference`. A supplied prefix or policy-generated action archive is labelled `specified_trajectory`. The recorder uses the registered Lite task, source visuals and released control frequency for published puzzle instances.

## Substep contact forces and torques

Add `--contact-wrenches` to the public `roboarc-lite replay` command to record `contact_wrenches.jsonl.gz`. The first JSON record declares the time step and coordinate frame. Each subsequent record describes one completed public PhysX solver substep, including steps without contacts. Internal settling before the episode clock starts is excluded. The stream records the normal impulse at each contact point and the friction impulse at each SDK patch anchor, with world positions in metres. Each impulse acts on actor A, with an equal and opposite impulse on actor B.

The `bodies` field sums the impulses and their moments around the declared world-space origin, and gives their time-averaged force and torque in N and N·m. These sums cover the normal and sliding impulses reported by PhysX. Angular-friction couples applied by the adapter, grasp constraints, joint drives and gravity have their own physical contributions. Buzz Wire capture projects each normal impulse at its contact point and each friction impulse at its SDK anchor in the moving pad frame. The grid records their pad-normal and in-plane magnitudes. The trace retains the signed impulses, positions and their moments about the pad centre.

For live access, enter `ContactWrenchStream(task, reference_world_m=(x, y, z))` from `task.RoboDojo.roboarc_lite.core.contact_wrenches` before stepping. Its `latest` field holds the last completed substep and clears when the task resets. Passing a path as the second argument records the same stream to a new gzip file.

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

The Lite reference recorder archives RGB images and camera calibration. Source puzzle images have sampled state in `states.jsonl`. Target puzzle runs save control-boundary state in `states.jsonl.gz`; target IKEA runs save measured generalized coordinates, velocities and applied controls in `qpos.npy`, `qvel.npy` and `applied.npy`. Use `result.json:trace_rows_valid` to read a partial IKEA array. The four native IKEA frame maps reconstruct elapsed time from the release renderer's fixed-step schedule, and the Isaac frame maps record the simulator's observed time. Physics step counts follow the relevant backend. In puzzles, `physics_step` is the benchmark tick, which may contain multiple solver substeps. In IKEA it counts individual fixed physics steps.

Optical depth, segmentation, optical tactile images and contact-force taxel arrays require separate sensor acquisition. Their availability cannot be inferred from an RGB stream, fingertip geometry, joint effort, grasp flag, or terminal contact count. The dedicated Buzz Wire multimodal recorder writes those channels to `sensors.h5` along with timestamps and per-sensor metadata. Its schema and data are specific to the episode that produced that file. A Lite reference labelled “complete” describes the official action/termination condition.

## Re-rendering a recorded IKEA target

To apply an updated visual material to an existing target recording, use the Isaac Python environment from the product launcher and a fresh output directory.

```sh
python scripts/roboarc_lite/media/render_ikea_trace.py \
  --trace /path/to/completed/isaac/ikea-svallet --out /path/to/new-render \
  --roboarc /path/to/RoboARC --scenes /path/to/prepared/ikea/scenes
```

At every recorded camera timestamp, the renderer restores the target's own measured generalized coordinates, velocities and applied controls. It verifies the stage's rendered rigid-body transforms against forward kinematics, writes the camera extrinsics, and checks for zero additional physics substeps. The result links to the original physical run and retains its original grade. `render_provenance.json` lists the input trace and rendering code hashes. Paired movies label these frames “target state re-render”. For a deliberately partial engineering validation trace use `--diagnostic-prefix`.

## Paired output

From the checkout, run

```sh
python scripts/roboarc_lite/media/index_media.py /path/to/roboarc-lite-experiment
```

Use `--watch` while independent source and target runs are completing. The native run supplies `native/<full-task-id>/manifest.json`, a tiled `reference.mp4` and `frames.csv`. The Isaac run supplies `isaac/<paper-alias>/media.json`, per-camera videos, `camera_frames.jsonl`, and its action provenance and terminal result. The standalone Buzz Wire run writes those files under `media/buzz-wire-3d-02-i01/isaac-reference/`. Both archives must match the published action SHA-256 and use the same camera names. The index reads the experiment’s `scope/lite_manifest.json` when supplied, otherwise it uses `scripts/roboarc_lite/lite.json` from the checkout. If either official run is replaced or withdrawn, the index withdraws its current comparison link and retains earlier versions in `media/pair-runs/`.

For a recorded controller episode and a replay of its actions, run `pair_reference.py --native /path/to/native --isaac /path/to/isaac --out /path/to/new-pair`. The two recordings must identify the same task and action archive SHA-256.

Each panel in a new paired movie shows its action origin and physical run’s final grade throughout the recording. The compositor uses the declared action source or the checked-in task and archive SHA-256 catalog. It includes the official reference mode when available. For a model-controlled Isaac run with a native replay of its actions, Isaac is labelled as the live controller and RoboARC as the replay. A supplied archive can be identified as matching a published archive by SHA-256. An unfinished prefix or interrupted run has no final grade, and a missing score appears as unknown. A target state re-render keeps the physical run’s grade and action origin.

`media/paired/<paper-alias>/` contains `full.mp4`, which shows every recorded frame on both timelines. After one recording ends, its panel shows the time of its last sample. A missing interior sample uses an empty labelled panel. `timeline.csv` marks each measured, ended and unsampled panel. The strict common-clock movie and map are `paired.mp4` and `alignment.csv`. Both movie paths refer to one file when all timestamps match. A midpoint poster and decoded input/output evidence are saved as `poster.jpg` and `audit.json`. The compositor joins elapsed simulator times anchored at each recorded step zero within 10 µs and preserves both original timestamps. Unmatched indices and individual terminal times are recorded in the audit. The audit also records the decoded frame count, dimensions and SHA-256 of each input movie, camera motion and low-contrast counts over paired frames, and the two actual terminal results when supplied by the runners. The `action_origin`, `terminal_grade` and `terminal_grade_state` fields capture the facts used by the on-screen labels. `axes.json` gives per-axis measured state errors in radians or metres on the common frame grid, and compares post-guard command targets when both engines archived them. Missing state or applied-command channels are marked unavailable. `media/index.json` lists the coverage of all official tasks, including runs pending a counterpart.
An experiment can nominate a physical build per task in `physics_selection.json`. For each task in its `tasks` map, `required_physics_sha256` matches the source tree recorded in `code_identity.json`. A nomination may also specify `required_model_compiler_sha256`. It checks every mapped native library recorded by the actual replay process. An opposed-fingertip calibration can also name the required geometry pairs and contact coefficients from `scene.json`. The index keeps a task pending until its selected physical run meets those conditions and has a complete result.

### Recording across an environment reset

Open a separate episode output for each reset. A movie and its frame index describe one monotonically increasing physical clock. In the live retained-camera test on Cast Coil 05 and IKEA SVALLET, a public reset after 41 controls preserved the original USD stage, actor prims, camera prims, and RTX RGB and calibration annotators. PhysX emitted two 625 µs initialization ticks during reset. The public observation returned control step 0, physics step 0 and time 0. Reapplying the first official action produced 40 SDK integration steps on Cast Coil and 4 on SVALLET, with equal measured joint states and object poses in the two episodes.

A zero-time render keeps physics fixed while RTX temporal filters converge. The first RGB sample after a reset can differ from the initial cold-start image. For photometric comparisons, record the render count, retain the original sample and compare against same-pose, same-backend pixel variation. In the retained-camera probe with the published visual assets and normal recording resolutions, the 48th zero-time draw had mean absolute RGB differences of 0.55–0.85 levels on the four Cast Coil cameras and 0.63 levels on SVALLET, on a 0–255 scale. All fell within the maximum seen across same-pose comparison samples on the same backend. Additional zero-time draws do not represent action samples. Each frame's calibration records the encoded image size. The scene description gives the original sensor dimensions. The standard 424×240 Lite puzzle movies use an 848×480 source rig at half resolution.

For schema-2 pair audits, `paired_frames` counts strict simultaneous samples. The legacy booleans `full_native_frames_covered` and `full_isaac_frames_covered` report whether every frame on that side has such a simultaneous partner. To verify coverage of the full movie, read `timeline.csv`: measured frame indices for each side cover its actual input once in order. `full_timeline_cells` gives totals of measured, unsampled and post-termination cells. A slightly different final physics time can therefore produce two measured terminal images in separate output frames.
