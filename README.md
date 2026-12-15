# RoboExact — Crossing the Vision-Contact Boundary

> **Refactored Benchmark Stack (`RoboExact` branch)** · Pre-refactor archive preserved intact on `RoboExact-20261205`.  
> Full dual-approved 32-task specification, hardware freeze gates, and 5-owner collaboration plan: see [`TASK_SPEC.md`](TASK_SPEC.md).

## Hardware, Renderer & Sensor Standard (100% Real Commercial Off-the-Shelf)

- **Robot & Photorealistic Simulation**:
  - **Physics**: `1 kHz` CUDA-Graph NVIDIA Newton 1.6.1 `SolverMuJoCo` + `FlashTac` (`ingest_rigid_mesh`, two-way rigid coupling with zero MJWarp double-counting).
  - **Rendering**: Real **NVIDIA Isaac Sim 6.2 RTX (`IsaacSimRTXRenderer`)** hosting the **official Franka FR3 Duo USD** (`assets/robots/fr3_duo_usd/fr3_duo.usda`, slanted shoulders `[±51.185°, -10.002°, ±26.548°]`), **official Franka Hand CAD** (`assets/usd/franka_hand.usd`), **`Panda-Adapter-GS-Mini` + `GelSight Mini`** (`assets/usd/gelsight_mini_finger_{pos,neg}_y.usd`), **`Intel RealSense D435i & 2× D405`** CAD (`assets/usd/realsense_{d435i,d405}.usd`), Thorlabs M6 optical table (`assets/usd/optical_lab_bench.usd`), and task PBR USD assets synced sub-millimeter (`< 0.001 mm`) from physics every `25 Hz` tick.
- **Gripper & 4-Condition Causal Tactile Protocol**:
  - Official **Franka Hand** (`80 mm` coupled stroke) + **`Panda-Adapter-GS-Mini.stp`** + **`GelSight Mini`** (`32×31×28 mm` housing, `25.25×20.75×4.25 mm` Shore 00-20 `80 kPa` elastomer, `18.6×14.3 mm` optical FOV, `25 FPS`).
  - **Track 1 (`25 FPS`)**: High-resolution `240×180` 3-LED photometric GelSight Mini RGB with physically advected `7×9` silicone marker dots + FOV heightmap + 2D marker flow.
  - **Track 2 (`25 FPS`)**: Calibrated force/torque/slip estimator trained strictly from Track 1.
  - **Track 3a (`25 Hz`)**: Phase-locked mechanical oracle (isolates representation/estimation error).
  - **Track 3b (`250 Hz`)**: High-rate mechanical oracle (isolates sampling-rate bottleneck).
  - **Separated Non-Tactile Force**: `1 kHz` native FR3 14-axis joint torques vs estimated 6-axis wrist wrench.
- **Option B — Strictly 7 Raw Authentic Commercial Camera Streams (NO Derived OpenCV SGBM Depth)**:
  - **Head `Intel RealSense D435i`** (3 raw streams + 6-DoF IMU):
    1. `head_d435i/rgb` (`OV2740`, `848×480`, `69.4°×42.5°`)
    2. `head_d435i/ir_left` (`OV9282`, `848×480`, `87°×58°`, `50 mm` baseline, official Isaac Sim 6.2 `StructuredLightCamera` 850 nm dot projector, DLAA off on IR only)
    3. `head_d435i/ir_right` (`OV9282`, `848×480`, `87°×58°`, `50 mm` baseline, zero crosstalk to RGB or wrists)
  - **Dual Wrists `2× Intel RealSense D405`** (4 raw streams, strictly locked `848×480`, `84°×58°`, `18 mm` baseline, IR-cut, zero IR projector, physical `42×42×23 mm` collision body):
    4–5. `left_wrist_d405/{rgb_left, rgb_right}`
    6–7. `right_wrist_d405/{rgb_left, rgb_right}`
- **Standard Dataset & Reproducible Replay (LeRobot Style)**:
  - Complete episodes stored losslessly in **HDF5 (`.hdf5`)** via `roboexact/io/hdf5_recorder.py`.
  - Reproducible interactive visualization & `.rrd` recording via `scripts/replay_hdf5_rerun.py` (`rerun <episode>.rrd`).

## Quickstart on `pku-l40`

> **CRITICAL Isaac Sim 6.2 Multi-GPU Note**: Do **NOT** export `CUDA_VISIBLE_DEVICES` when running Isaac Sim 6.2 RTX (it breaks Vulkan-to-CUDA GPU matching on multi-GPU hosts). Keep `CUDA_VISIBLE_DEVICES` unset and select a healthy GPU via `--device cuda:0` (skip known faulty slots `3` and `4`).

```bash
git clone -b RoboExact git@github.com:chang-xinhai/RoboDojo.git RoboExact
cd RoboExact
source scripts/setup_l40.sh

# 1. Day-0 Hardware Freeze Gate (g_min, g_max, d_throat, W_outer, F_min(Δw), P8 4.25mm PSF)
/data/bupt/IsaacLab/.venv/bin/python scripts/day0_hardware_audit.py

# 2. Run mandatory CI gates (Camera Specs + HDF5 Schema + FlashTac Conservation + Hardware Freeze + 6-DoF Replay + G7 Canary)
/data/bupt/IsaacLab/.venv/bin/python scripts/run_ci_gate.py --full

# 3. Run G7 Canary Batch with Real Isaac Sim 6.2 RTX + cuRoboV2-Fast + HDF5 + Rerun `.rrd`
/data/bupt/IsaacLab/.venv/bin/python scripts/run_g7_canary.py \
    --difficulties L1 L2 L3 --episodes-per-level 4 --render-backend isaac_rtx --device cuda:0

# 4. Replay any HDF5 episode into a reproducible Rerun `.rrd` recording (or open live with `--spawn`)
/data/bupt/IsaacLab/.venv/bin/python scripts/replay_hdf5_rerun.py outputs/g7_canary/g7_L1_seed1505971913.hdf5 --save-rrd episode.rrd
rerun episode.rrd
```

## Adding a New Task (Clone `g7_maxwell_mount`)

Every task in `Pilot-8 / Core-16 / Full-32` lives under `roboexact/tasks/<task_id>/`:
1. `task.yaml`: `L1 / L2 / L3` difficulty randomization bounds & tolerances.
2. `assets.py`: Watertight manifold CAD/procedural meshes (`is_volume=True`) + matching PBR `.usd` assets built via headless Blender (`scripts/build_usd_assets_blender.py`) under `assets/usd/`.
3. `env.py`: `@register_task("<task_id>")` subclassing `RoboExactTask` with strict `get_visible_state_proxy()`, `get_usd_assets()`, and deterministic physical `evaluate()`.
4. `expert_controller.py`: Strictly isolated `step(obs, visible_state_proxy) -> ActionPacket` using `CuRoboV2ArmPlanner` (`NVlabs/curobo v0.9.0`) + closed-loop tactile feedback.
5. Verify via `scripts/run_ci_gate.py --full`, generate `.hdf5` + `.rrd`, inspect RTX & GelSight Mini keyframes, and open a PR.

## Pre-Submission Anonymization

```bash
python scripts/export_anonymous_release.py --src . --dst /tmp/roboexact_anonymous_release
```
