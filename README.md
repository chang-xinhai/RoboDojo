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

## Implemented Flagship Tasks (5 Registered — 100% Real Isaac Sim 6.2 RTX Verified)

| Task ID | Quadrant | Core Physical Challenge & Non-Privileged Hidden Variable | L1/L2/L3 Pass Rate | Key Physical Verification & Ablation |
| :--- | :--- | :--- | :--- | :--- |
| **`c4_overcenter_latch_vial`** | `Q3_Force` | Nonlinear `11–16 N` over-center detent with `2.5 mm` (~8 ms) snap-through cliff beside a `65 g` free borosilicate vial (`16/12/9 mm` clearance). Hidden `f_peak_n`, `s_crit_m`. | **6/6 (100%)** | Vial tilt `0.001–0.034°`, `0.0 N` impact, `6.55 mm` L3 clearance; blind open-loop ablation tips vial (`5.72°` tilt, `-4.89 mm` collision). |
| **`g1_planetary_gearbox`** | `Q1_Geometry` | `m = 4.5 mm` involute planetary gearset (`8T/10T/28T`, `0.90 mm` backlash) inclined `5/12/20°` with guaranteed `±12–18°` initial tooth-on-tooth clash. Hidden `theta_sun`, unknown tooth phase. | **6/6 (100%)** | `pos_err = 0.030–0.203 mm`, `axial_err = 0.001–0.013 mm`, `0.05 N·m` virtual torque spin `0.69–2.35°`; open-loop without tactile phase search jams on crests (`axial_err = 13.99 mm`). |
| **`f1_fairing_hex_fastener`** | `Q2_Fitting` | Opaque motorcycle fairing hides `12 mm` rear hex boss vs circular dummy (`true_slot ∈ {0, 1}`) above a brittle hydraulic brake hose (`≤ 2.5 N` MJWarp + 250 Hz pad guard). | **6/6 (100%)** | `0.0 N` & `0` rigid brake contacts, `89.70–89.98°` quarter-turn lock (`≤ 3°` tol), `15 N` pull-out retention `0.507–0.510 mm`. |
| **`f5_blind_dovetail_wedge`** | `Q2_Fitting` | 100% symmetric shrouded mortise hides `15°` skewed dovetail undercut direction (`slide_dir ∈ {-1, +1}`); bimanual tenon slide + tapered locking wedge (`≥ 5 N` seat). | **6/6 (100%)** | `20 N` pull-out (`0.25 s`) displacement `3.12–4.17 mm < 4.5 mm`; unkeyed ablation ejects **`119.62 mm`** (**38×** physical separation). |
| **`g7_maxwell_mount`** | `Q1_Geometry` | Canary kinematic Maxwell optical mount (`3×` steel balls into `V`-grooves) with telescoping post height randomization. | **9/9 (100%)** | `pos_err = 0.002–0.003 mm`, `rot_err = 0.000–0.001°`, `t_roll_rendered = 90.96 s`. |

## Quickstart on `pku-l40`

> **CRITICAL Isaac Sim 6.2 Multi-GPU Note**: Do **NOT** export `CUDA_VISIBLE_DEVICES` when running Isaac Sim 6.2 RTX (it breaks Vulkan-to-CUDA GPU matching on multi-GPU hosts). Keep `CUDA_VISIBLE_DEVICES` unset and select a healthy GPU via `--device cuda:0` (skip known faulty slots `3` and `4`).

```bash
git clone -b RoboExact git@github.com:chang-xinhai/RoboDojo.git RoboExact
cd RoboExact
source scripts/setup_l40.sh

# 1. Day-0 Hardware Freeze Gate (g_min, g_max, d_throat, W_outer, F_min(Δw), P8 4.25mm PSF)
/data/bupt/IsaacLab/.venv/bin/python scripts/day0_hardware_audit.py

# 2. Run mandatory CI gates (14 tests: Camera Specs, HDF5 Schema, FlashTac Conservation, Hardware Freeze,
#    6-DoF Replay Determinism, Flagship CAD Watertightness, Proxy Counterfactual Isolation & AST Expert Isolation)
/data/bupt/IsaacLab/.venv/bin/python scripts/run_ci_gate.py --full

# 3. Run any flagship task with Real Isaac Sim 6.2 RTX + Bimanual cuRoboV2-Fast + Lossless HDF5
/data/bupt/IsaacLab/.venv/bin/python scripts/run_task_batch.py \
    --task f1_fairing_hex_fastener --difficulties L1 L2 L3 --episodes-per-level 2 \
    --render-backend isaac_rtx --no-rrd --device cuda:0 --out-dir outputs/rtx_f1

# 4. Replay any HDF5 episode into a reproducible Rerun `.rrd` recording (or open live with `--spawn`)
python scripts/replay_hdf5_rerun.py outputs/rtx_f1/f1_fairing_hex_fastener_L3_seed1831264653.hdf5 --save-rrd episode.rrd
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
