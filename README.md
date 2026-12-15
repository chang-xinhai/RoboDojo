# RoboExact — Crossing the Vision-Contact Boundary

> **Refactored Benchmark Stack (`RoboExact` branch)** · Pre-refactor archive preserved intact on `RoboExact-20261205`.  
> Full dual-approved 32-task specification, hardware freeze gates, and 5-owner collaboration plan: see [`TASK_SPEC.md`](TASK_SPEC.md).

## Hardware & Sensor Standard (100% Real Commercial Off-the-Shelf)

- **Robot**: Official stationary **Franka FR3 Duo** (`fr3v2_1`, slanted shoulders `[±51.185°, -10.002°, ±26.548°]`, 14-DoF + distinct `1 kHz` native joint torque vs estimated 6-axis wrist wrench).
- **Gripper & Tactile**: Official **Franka Hand** (`80 mm` coupled stroke) + **`Panda-Adapter-GS-Mini.stp`** + **`GelSight Mini`** (`32×31×28 mm` housing, `25.25×20.75×4.25 mm` elastomer, `18.6×14.3 mm` optical FOV, `25 FPS`), simulated at `1 kHz` (Warp CUDA-Graph captured `MJWarp + FlashTac` `ingest_rigid_mesh` two-way rigid coupling with zero MJWarp double-counting, logging `250 Hz` Track 3b & `1 kHz` joint torque telemetry).
- **4-Condition Causal Tactile Protocol**:
  - **Track 1 (`25 FPS`)**: Physical-equivalent GelSight Mini RGB, heightmap, marker flow (cropped to real `18.6×14.3 mm` FOV).
  - **Track 2 (`25 FPS`)**: Calibrated force/torque/slip estimator trained from Track 1.
  - **Track 3a (`25 Hz`)**: Phase-locked mechanical oracle (isolates representation/estimation error).
  - **Track 3b (`250 Hz`)**: High-rate mechanical oracle (isolates sampling-rate bottleneck).
- **7-Viewport Commercial Camera Rig (Unmutated Native Specs)**:
  - **Head**: `Intel RealSense D435i` (`OV2740` RGB `69.4°×42.5°` + `OV9282` Active-IR L/R `50 mm` baseline `87°×58° @ 848×480` + light-linked `850 nm` random-dot projector + `align_to_color` + 6-DoF IMU).
  - **Dual Wrists**: `2× Intel RealSense D405` (`OV9782` IR-cut passive stereo, `18 mm` baseline, **strictly locked at `848×480`** [`MinZ=70 mm`, `84°×58°` FOV], `42×42×23 mm` physical collision chassis, zero IR projector).

## Quickstart on `pku-l40`

> **GPU Note**: Skip known faulty slots `3` and `4` (`CUDA_VISIBLE_DEVICES=0`, `1`, `2`, `5`, `6`, or `7`). `roboexact.core.gpu_guard.select_healthy_cuda_device()` automatically probes and skips unhealthy GPUs.

```bash
git clone -b RoboExact git@github.com:chang-xinhai/RoboDojo.git RoboExact
cd RoboExact
export CUDA_VISIBLE_DEVICES=0
source scripts/setup_l40.sh

# 1. Day-0 Hardware Freeze Gate (g_min, g_max, d_throat, W_outer, F_min(Δw), P8 4.25mm PSF)
/data/bupt/IsaacLab/.venv/bin/python scripts/day0_hardware_audit.py

# 2. Run mandatory CI gates (Camera Specs + Rigid FlashTac Conservation + Hardware Freeze + 6-DoF Replay + G7 Canary)
/data/bupt/IsaacLab/.venv/bin/python scripts/run_ci_gate.py --full

# 3. Run G7 Canary Batch with official cuRoboV2-Fast (v0.9.0) + 1280x720 Spectral_r QA video
/data/bupt/IsaacLab/.venv/bin/python scripts/run_g7_canary.py --difficulties L1 L2 L3 --episodes-per-level 5
```

## Adding a New Task (Clone `g7_maxwell_mount`)

Every task in `Pilot-8 / Core-16 / Full-32` lives under `roboexact/tasks/<task_id>/`:
1. `task.yaml`: `L1 / L2 / L3` difficulty randomization bounds & tolerances.
2. `assets.py`: Watertight manifold CAD/procedural meshes (`trimesh` or headless Blender `.obj/.stl/.glb` exported locally on Mac Mini and uploaded to `assets/tasks/<task_id>/` on L40) + exact MJWarp collision geometry (`is_watertight=True, is_volume=True`).
3. `env.py`: `@register_task("<task_id>")` subclassing `RoboExactTask` with strict `get_visible_state_proxy()` (pure numeric/dict data only!) and deterministic physical `evaluate()`.
4. `expert_controller.py`: Strictly isolated `step(obs, visible_state_proxy) -> ActionPacket` using `CuRoboV2ArmPlanner` (`NVlabs/curobo v0.9.0`) + closed-loop tactile feedback.
5. Verify locally + on L40 (`python scripts/run_ci_gate.py --full`, `python scripts/run_g7_canary.py ...`), visually inspect rendered `1280×720` `Spectral_r` keyframes, and submit PR.

## Pre-Submission Anonymization

```bash
python scripts/export_anonymous_release.py --src . --dst /tmp/roboexact_anonymous_release
```
