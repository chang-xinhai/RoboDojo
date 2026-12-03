# RoboDojo scripts

## Public entry points

| Script | Purpose |
| --- | --- |
| [robodojo.sh](robodojo.sh) | Main CLI: `doctor`, `eval`, `buzz-wire`, `client`, `smoke`, `benchmark`, `dimensions`, `summarize`, `tasks` |
| [install.sh](install.sh) | One-time environment setup (conda, Isaac Sim, submodules) |
| [init_assets.sh](init_assets.sh) | Download robot/object assets |
| [eval_policy.sh](eval_policy.sh) | Isaac Sim eval client (called by `robodojo.sh client` and XPolicyLab) |

## Simulator installation

`bash scripts/install.sh --install` requires conda on PATH and creates or
activates `RoboDojo` with Python 3.12. Export `ROBODOJO_SIM_ENV` to use another
simulator environment for both installer and doctor. An existing Python 3.11 env is rejected before Python
package installation. Policy server environments are managed separately by XPolicyLab.

The ordered steps are `system`, `conda`, `submodules`, `isaaclab`, `base_deps`,
`curobo`. Resume with `--from STEP`; `isaacsim` aliases `isaaclab` because
upstream's locked install resolves Sim and Lab together. Submodule updates
honor the recorded Git commits. Lab's official `uv.lock` and overrides own
runtime versions, including Torch cu130 and Warp. The sole compatibility
exception is NumPy `>=2,<2.5`: upstream's NumPy 2.5.1 conflicts with its locked
Numba 0.64 import guard. The Lab step skips that NumPy lock entry and immediately
installs NumPy within the supported range. Additional RoboDojo and cuRobo
dependencies resolve against that lock with the same NumPy bound. Optional Lab
extras are not selected beyond `isaacsim`; the upstream base still includes its
own packages.

`bash scripts/robodojo.sh doctor --skip-policy` checks source commit identity,
editable paths, versions, loaded Torch/NumPy and planner imports. Numba
imports check NumPy compatibility. The inspected Sim kernel/urllib3 and Sim core/fsspec
overrides are reported individually as warnings; other dependency
conflicts fail. `--skip-isaac` skips these runtime checks and cannot certify the
runtime. The doctor does not launch Kit or execute GPU kernels. End-to-end
RoboDojo runtime migration and a fresh install remain unvalidated at this stage.

## RoboARC 3D Buzz Wire

The `buzz-wire` command loads the RoboDojo task registry entry `buzz_wire_3d` with the frozen scene's Franka Panda and Robotiq 2F-85. It accepts the seven arm joint targets and native gripper command at 40 Hz. Policies can also return a TCP pose and a gripper target. The runtime advances contacts and articulation dynamics in Isaac Sim / PhysX. It uses RoboARC's MJCF for geometry and kinematics, and its original predicate for scoring.

Use an Isaac Sim 6.2 / Isaac Lab 3 environment with MuJoCo (model parsing and kinematics), trimesh, SciPy, OpenCV, h5py and the checkout's pinned Lab packages. Place the TacSL R15 calibration files `bg.jpg` and `polycalib.npz` in `$CALIBRATION/gelsight_r15_data/`. Set `ISAAC_PYTHON` to the simulator's Python or run in the activated environment.

From this checkout, fetch the released scene and run the included [closed-loop controller for 06-i01](buzz_wire/example_policy_06.py). Set `ROBOARC_ROOT` to a clone of `chang-xinhai/RoboARC` at `f74441ed963badb984ee49b5452a047dcaf8f848` and `OUTPUT` to a fresh directory. To run another policy, set `POLICY` to a Python file exporting `Agent(description)` with an `act(observation)` method.

```bash
python "$ROBOARC_ROOT/source/images/roboarc/prepare_nyx_studio.py"
python scripts/buzz_wire/fetch_frozen.py \
  "$ROBOARC_ROOT/scripts/roboarc/assets.json" /tmp/roboarc-buzz-scenes 06
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_CORETYPE=Haswell \
  -e NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_ICL,AVX512_CNL,AVX512_SPR \
  -v "$PWD/scripts/buzz_wire/prepare_visuals.py:/prepare_visuals.py:ro" \
  -v /tmp/roboarc-buzz-scenes:/instances -w /tmp \
  ghcr.io/mll-lab-nu/roboarc@sha256:96a0a895c0e4934adca39f7a370e67bf82bfb4db7ef049131a3ac0dc9d0f9057 \
  python /prepare_visuals.py /instances
bash scripts/robodojo.sh buzz-wire \
  --roboarc "$ROBOARC_ROOT" --instance /tmp/roboarc-buzz-scenes/buzz-wire-3d-06-i01 \
  --calibration "$CALIBRATION" --policy "${POLICY:-scripts/buzz_wire/example_policy_06.py}" --out "$OUTPUT" \
  --camera-stride 4 --max-steps 5500
"$ISAAC_PYTHON" -m src.buzz_wire_capture.verify_capture "$OUTPUT"
```

The historical 06-i01 recording at the physics revision published in `d909314` scored 1 after 3,751 controls (93.7575 simulated seconds). GPT-6.2 Astra Extra High generated the feedback controller. It used measured robot and wand poses and landed 1.594 mm and 0.0685° from the goal. Two independent replays reproduced the score. The recording contains 939 frames per camera and tactile pad.

A fresh check on the revised contact implementation in `3b4ac7f` found two regressions on the same seed. Replaying those fixed commands completed the route but released the wand 87.67° from the goal, scoring 0. Running the original controller in feedback touched the wire on control 2,225 and scored 0. The capture's `launch.json` records its policy hash, source archive hash, checkout revisions, and loaded MJCF compiler. An extracted source archive can run with the same external simulator, calibration and frozen assets.

The [paired 06-i01 recording](buzz_wire/examples/astra-06.mp4) shows two independent GPT-6.2 Astra Extra High controllers. The MuJoCo controller succeeded after 2,861 commands (71.515 s). Its three camera streams were rendered by replaying its own actions. The lower lane was recorded live in Isaac Sim. The revised example controller passed in 3,735 commands (93.360 s), ending 2.522 mm and 0.229° from the goal after one second of stable release. Three RGB-D cameras and two tactile pads each captured 935 frames. The native run's last frame stays on screen after it ends. [Recording identities and measurements](buzz_wire/examples/astra-06.json).

With the revised controller and the previous Cartesian solver, the ring touched the rail at command 2,264. The current solver retries a stalled seeded request from the measured arm posture using joint bounds inside the optimization. On a second independent Isaac run, all 3,735 measured arm and wand poses matched the recording. Replaying the recorded commands in Isaac Sim also reproduced the score and terminal metrics. The same policy also succeeded with the 3.14 MJCF compiler. Feeding the recorded Isaac commands to unmodified MuJoCo completed the route with a final orientation error of 125.95°, for a score of 0.

To replay the recorded actions from reset, run:

```bash
"$ISAAC_PYTHON" -m src.buzz_wire_capture.replay \
  --roboarc "$ROBOARC_ROOT" --instance /tmp/roboarc-buzz-scenes/buzz-wire-3d-06-i01 \
  --visual-assets /tmp/roboarc-buzz-scenes/buzz-wire-3d-06-i01/source_visuals \
  --trajectory "$OUTPUT/trajectory.npz" --out "${OUTPUT}-replay"
```

To independently exercise stationary and first-tick metal-contact controls on a fixture, run `bash scripts/robodojo.sh buzz-wire --check-scene --roboarc "$ROBOARC_ROOT" --instance /tmp/roboarc-buzz-scenes/buzz-wire-3d-06-i01 --out /tmp/buzz-scene-check.json`. This diagnostic moves the ring into contact after a fresh reset. It writes to a new JSON file.

The fetcher also accepts base IDs `02`, `04`, `07` and `10`. Add `--seeds 0 1 2` after the base IDs to fetch all three published appearances. For appearance 1 or 2, point `--instance` at `<base>/seeds/1` or `<base>/seeds/2`. The release stores a dynamics seed and a separate appearance seed. The loader verifies the frozen instance and scene asset digests against the release. The recording client binds GLB and URDF files from `<instance>/source_visuals` after verifying their published byte hashes. You can supply a separate per-instance directory with `--visual-assets`. When the default cache is absent, the client records `generated_from_source` in `scene.json` and uses locally generated mesh tessellation. `--camera-stride` counts control steps between synchronized captures (10 is 4 Hz). `trajectory.jsonl` records commands, robot and wand state, task metrics and contacts. `frames.jsonl` indexes images and calibration by simulation step. `sensors.h5` contains the three camera streams and both tactile pads. The termination reason in `result.json` distinguishes success, task failure and an experiment step limit.

The default Buzz Wire tactile projection uses each PhysX contact point and friction anchor at its measured position on the moving pad. In `sensors.h5`, `taxel_contact_count` counts normal points and `taxel_friction_anchor_count` counts anchors. Each force grid gives the mean force magnitude in newtons over its camera interval. To reproduce the projection used by the original 06-i01 recording, pass `--tactile-force-method nearest_point_v1`.

## RoboARC-Lite official reference replays

The migration playbook includes a tested replay and video-pairing example, along with measurements from the transferred tasks. [Migration debugging handbook (Chinese)](roboarc_lite/MIGRATION_PLAYBOOK.md)

For Bed Bolt 03, Cast Keyhole 03 and 05, Hedgehog in Cage 07 and Knot Untying 05, `roboarc-lite replay-example` selects the exact action file and Isaac physics configuration that produced the published success. The examples include paired MuJoCo and Isaac movies, grades and commands. [Corrected replay examples](roboarc_lite/examples/corrected/README.md)

The published Lite suite contains 30 seed-zero reference sequences across six constraint categories. The registry, instance file hashes and reference action hashes live under `scripts/roboarc_lite`. Follow the task list in [the benchmark appendix](https://arxiv.org/html/2611.33390v1#A6.T23).

Use the RoboDojo Isaac Sim 6.2 environment and a checkout of RoboARC at `f74441ed963badb984ee49b5452a047dcaf8f848`. Preparation isolates the geometry dependencies used by each task. These include `python-fcl==0.7.0.11` for the tasks that load FCL scenes, `tetgen==0.8.2` for the four capsule-rope tasks, and the published image’s Trimesh 5.1.0 for Orbits. The three blanket tasks use Newton 1.6.1 with the released Warp 1.18.0 Linux x86-64 wheel. Prepare verifies its SHA-256, installs it under the experiment’s `source-geometry/warp`, and repairs incomplete or outdated copies when repeated on existing scenes. The wheel supports Isaac’s Python 3.12 and has the package tag `py3-none-manylinux_2_28_x86_64`. The prepare command uses Docker to extract the published puzzle or IKEA image and verify its files. It also installs the puzzle presentation assets in the experiment directory. Omitting `--task` prepares the entire suite.

```bash
export ROBOARC_ROOT=/path/to/RoboARC
export ISAAC_PYTHON=/path/to/RoboDojo/bin/python
export RUNS=/path/to/roboarc-lite-experiment
bash scripts/robodojo.sh roboarc-lite list --roboarc "$ROBOARC_ROOT"
bash scripts/robodojo.sh roboarc-lite prepare --task cast-coil-05 \
  --roboarc "$ROBOARC_ROOT" --out "$RUNS/instances"
bash scripts/robodojo.sh roboarc-lite native --task cast-coil-05 --roboarc "$ROBOARC_ROOT" \
  --instances "$RUNS/instances" --out "$RUNS/native/roboarc-cast-coil-05-i01"
bash scripts/robodojo.sh roboarc-lite replay --task cast-coil-05 \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances" --out "$RUNS/isaac/cast-coil-05"
```

The target launcher checks the reference hash, freezes the Python implementation, and starts Isaac from that private snapshot. The run includes the archived source bytes. Its code identity also records the MuJoCo binding and compiler versions and the SHA-256 of the packaged compiler library when available. At completion it records the imported RoboARC task files, the published runtime binding and the numerical library versions in the target process. If a loaded puzzle protocol differs from the checksum in the release binding, the replay reports an error. It records RGB streams, frame calibration, measured robot and task states, and the terminal predicate in the output directory. `--max-steps` and `--no-video` support diagnostic runs. The three blanket tasks couple the source Newton VBD cloth to Isaac's rigid bodies. Reference exhaustion, a strict success, a contact review, and a task failure are distinct results. Early termination can produce a shorter trajectory on either engine. The [media instructions](roboarc_lite/media/README.md) describe synchronization and playback. The [reference validation table](roboarc_lite/VALIDATION.md) lists the two engine scores and the immutable recording ID for every task.

For the 26 puzzle tasks, `prepare` installs the Python 3.12 bindings for MuJoCo 3.14.0 and the native MJCF library from the published puzzle image. The image library has SHA-256 `52e2a24e927ccac047b13576ff9fcbe455bc9a12b0d2e0bf1868bb7ca5be2e4d`. It compiles the original scene and evaluates kinematics. Isaac Sim integrates the rigid motion and contacts. On Linux, `code_identity.json` records the mapped compiler libraries and whether their bytes match the release. The four IKEA tasks load the identical native library with the Python bindings from the pinned IKEA image. Their replay, trace renderer and IKEA365 support probe verify the library before Kit starts. Preparation validates the installed compiler files against the image manifest and can repair a damaged installation. Existing combined installations can use the identical library in the prepared IKEA directory. A standalone scene uses the same verified library from the Python environment. To update an earlier puzzle-only preparation, rerun `prepare` with the same output directory and `--physics-only`.

Wire Splicing 01 starts after the published instance has settled for 600 physics ticks. Its packaged [initial state](../task/RoboDojo/roboarc_lite/deformable/wire_splicing_01_birth.npz) comes from MuJoCo 3.14.0's `world.export_settled_state(path, settled_ticks=600)` immediately after the official seed-zero `Session.reset()`. The source reported `state_sha=3f36d852dfc7bc65`. Two independent builds produced SHA-256 `969b5507404521f6daae1c72224648bbef3cf78a03425f27cf216e4936ad5219`. It supplies the initial velocities, equality data and plastic rest orientations. PhysX integrates every subsequent action.

Wire Splicing and Fiber Bundling use spherical joints with the released plastic return law and viscous torque. Their implicit velocity update adds the substep duration times the source damping coefficient to the corresponding PhysX joint armature. The source mass, inertia tensor, elastic torque and rest orientations enter separately. Both scenes use the PhysX projected Gauss–Seidel joint solve.

To verify repeated resets on one Isaac stage, prepare `blanket-fold-01` and run the following from the repository root with the Isaac and RoboARC puzzle dependencies active. The check compares joint positions, velocities, object poses, welds and outcomes at every control row through a natural two-handed grasp. For the blanket it also compares the material-point state, pin sets, offsets and forces. The same check supports `--task bed-bolt-05`, `cast-coil-05`, `fiber-bundling-09`, `rope-threading-06`, `slotted-post-ring-02` and `wire-splicing-01` after preparing the corresponding task. The [convex envelope maintenance guide](maintenance/convex_envelopes/README.md) covers the cooked collision geometry used by the ports. Rope Threading verifies the actual SDK rest offsets and compliant spring coefficients for every capsule at reset and after a natural grasp. Cast Coil also restores the mechanical state and checks the world poses against the USD stage before advancing physics. The Bed Bolt check also compares the cooked shank surface and solid volume with the released mesh.

```bash
PYTHONPATH=".:${PYTHONPATH:-}" "$ISAAC_PYTHON" tests/roboarc_lite/check_episode_reset.py \
  --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances"
```

The replay command loads each puzzle’s prepared scene compiler and geometry packages before Isaac Kit starts. When constructing a puzzle through the task registry, call the same preparation in a fresh Python process before importing Isaac. The three blanket tasks also load their prepared Warp runtime here.

```python
from pathlib import Path
from task.RoboDojo.task_registry import load_task_class

instance = Path("/path/to/roboarc-lite-experiment/instances/blanket-fold-01-i01")
source = Path("/path/to/RoboARC")
_, puzzle = load_task_class("roboarc_lite")
puzzle.prepare_runtime(instance, source)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
task = puzzle(instance, source, app)
```

For IKEA assemblies, pass the prepared scene directory to both calls, for example
`Path("/path/to/roboarc-lite-experiment/ikea/scenes/svallet")`. The registry selects the
IKEA compiler and restores the released assembly state. `task.reset()` returns the initial
observation, `task.step(row)` applies the published actuator order, and `task.close()`
releases the physics engine.

If a blanket scene was prepared with an earlier release, run the normal prepare command for its alias. Adding `--physics-only` installs or repairs the numerical dependency and reuses the existing visual assets. A runtime mismatch after Kit has imported Warp requires starting a fresh Python process. For each official blanket replay, `code_identity.json` records the imported Warp and Newton versions, the wheel and package hashes, the loaded native libraries and the Newton solver implementation.

To check the public drive effort against the last solver substep, run the following on a prepared task. It samples live articulation tensors immediately before integration and checks the reported load against an independent evaluation of the released actuator. The control boundary also contains the integrated joint position and velocity.

```bash
PYTHONPATH=".:${PYTHONPATH:-}" "$ISAAC_PYTHON" tests/roboarc_lite/check_effort_phase.py \
  --task interlocked-claws-08 --roboarc "$ROBOARC_ROOT" --instances "$RUNS/instances"
```

For an IKEA scene, the following check repeats 160 published controls after ordinary contact and after applying a 2 N load. It also runs the next 32 commands three times from the same checkpoint. It compares measured body fields, joint state, each contact, external forces, weld events and the simulation clock. It checks the USD transforms returned by reset and checkpoint restoration against the live rigid bodies before any camera capture or physics step. For `ikea365`, it also reads the actual cooked screw-core vertices from PhysX and checks the outer faces, covered volume, and cell interiors against the released mesh. The accepted short task names are `ikea365`, `kyrre`, `stegesund` and `svallet`.

```bash
PYTHONPATH=".:${PYTHONPATH:-}" "$ISAAC_PYTHON" tests/roboarc_lite/check_ikea_reset.py \
  --task kyrre --roboarc "$ROBOARC_ROOT" --scenes "$RUNS/ikea/scenes"
```

IKEA365's published verifier applies a 2 N load for its strict support check once the endpoint and operation history qualify. The port runs that check in a second headless Isaac process on the same device settings. The recorded episode keeps its contact state and clock. When the check runs, `code_identity.json` includes its imported modules and device settings under `support_probes`. The IKEA launcher defaults to the Isaac Sim Kit pool of 16 workers with one physics solver thread. Set `ROBOARC_KIT_THREADS`, `ROBOARC_ISAAC_GPU` and `ROBOARC_PHYSICS_GPU` to control the worker count, renderer and CUDA physics device respectively.

## Typical eval flow

```text
robodojo.sh eval
  -> scripts/internal/run_policy_eval.sh
    -> policy server (localhost) + sim client

Split / multi-machine (see docs/SPLIT_EVAL.md):

robodojo.sh server  ->  scripts/internal/run_policy_server.sh  ->  policy server (bind 0.0.0.0)
robodojo.sh client  ->  scripts/eval_policy.sh  ->  src/eval_client/main.py
```

Run one or more official capability dimensions in a benchmark sweep:

```bash
bash scripts/robodojo.sh dimensions
bash scripts/robodojo.sh benchmark \
  --dimension memory,long-horizon \
  --policy-dir XPolicyLab/policy/<POLICY> \
  --ckpt <CHECKPOINT> \
  --policy-env <ENV> \
  --eval-num native
```

Available dimensions are `generalization`, `memory`, `precision`,
`long-horizon`, and `open`. Generalization includes both the 12 standard tasks
and their 12 runnable `_random` layout variants. Combine `--dimension` with
`--only` or `--tasks-file` to narrow a dimension further.

## Auto multi-GPU grouping

`robodojo.sh smoke` and `robodojo.sh benchmark` now support balanced
multi-GPU execution driven by the runtime table in `../optimal_8group.txt`.
Pass a concrete GPU id list and RoboDojo will partition the selected tasks
online instead of relying on a hard-coded task group.

Dry-run example:

```bash
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/ACT \
  --ckpt test_ckpt \
  --policy-env RoboDojo \
  --eval-num 1 \
  --gpu-ids 0,2,5,7 \
  --dry-run
```

Launch only a subset of tasks:

```bash
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/ACT \
  --ckpt test_ckpt \
  --policy-env RoboDojo \
  --eval-num native \
  --only imitate_sorting_sequence,pour_by_language,play_tic_tac_toe \
  --gpu-ids 0,1,3
```

## Internal (`internal/`)

Not intended for direct daily use. Called by `robodojo.sh` or policy utilities.

| File | Called by |
| --- | --- |
| [verify_install.sh](internal/verify_install.sh) | `robodojo.sh doctor` |
| [task_inventory.py](internal/task_inventory.py) | `robodojo.sh tasks` |
| [smoke_all_tasks.sh](internal/smoke_all_tasks.sh) | `robodojo.sh smoke` / `benchmark` |
| [summarize_result.py](internal/summarize_result.py) | `robodojo.sh summarize` |
| [stat_score_distribution.py](internal/stat_score_distribution.py) | Offline score histogram analysis (manual) |

## Docker

Container install and smoke tests live under [../docker/](../docker/), not here.

## Policy-specific scripts

Training, data prep, and per-policy `eval.sh` live in [../XPolicyLab/policy/](../XPolicyLab/policy/) (submodule).
