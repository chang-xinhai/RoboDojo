# RoboExact — Crossing the Vision-Contact Boundary

> **Refactored Benchmark Stack (`RoboExact` branch)** · Pre-refactor archive preserved intact on `RoboExact-20261205`.  
> Full dual-approved 32-task specification, hardware freeze gates, and 5-owner collaboration plan: see [`TASK_SPEC.md`](TASK_SPEC.md).

## Hardware, Renderer & Sensor Standard (100% Real Commercial Off-the-Shelf)

- **Robot & Photorealistic Simulation**:
  - **Physics**: `1 kHz` CUDA-Graph NVIDIA Newton 1.6.1 `SolverMuJoCo` + `FlashTac` (`ingest_rigid_mesh`, two-way rigid coupling with zero MJWarp double-counting).
  - **Rendering**: Real **NVIDIA Isaac Sim 6.2 RTX (`IsaacSimRTXRenderer`)** configured in **stateless `PathTracing` (`M3`: `spp=2`, `maxBounces=6`, `maxSpecularAndTransmissionBounces=8`, `OptiX denoiser ON`, `sampledLighting=False`, `StudioDome=680 + FillCameraFront`)** to completely eliminate `RealTimePathTracing` / ReSTIR DI 1-SPP temporal boiling and 2-pass DLSS/NRD history poisoning across RGB and Active-IR while preserving true stereo disparity. Hosts the **official Franka FR3 Duo USD** (`assets/robots/fr3_duo_usd/fr3_duo.usda`, slanted shoulders `[±51.185°, -10.002°, ±26.548°]`), **official Franka Hand CAD** (`assets/usd/franka_hand.usd`), **`Panda-Adapter-GS-Mini` + `GelSight Mini`** (`assets/usd/gelsight_mini_finger_{pos,neg}_y.usd`), **`Intel RealSense D435i & 2× D405`** CAD (`assets/usd/realsense_{d435i,d405}.usd`), Thorlabs M6 optical table (`assets/usd/optical_lab_bench.usd`), and task PBR USD assets synced sub-millimeter (`< 0.001 mm`) from physics every `25 Hz` tick.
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

| Task ID | Quadrant | Core Physical Challenge & Non-Privileged Hidden Variable | L1/L2/L3 Pass Rate | Key Physical Verification & FAIL-vs-SUCCESS Ablation |
| :--- | :--- | :--- | :--- | :--- |
| **`c4_overcenter_latch_vial`** | `Q3_Force` | **Unbolted** `1.40 kg` stainless-steel RX-04 lab case (`μ = 0.50`, slides at `6.87 N < 11–16 N` pull) + `2.5 mm` (~8 ms) over-center detent cliff directly ahead of a crowded **2×3 rack of 6 dynamic `65 g` borosilicate reagent bottles** (Amber/Teal/Cobalt). Hidden `f_peak_n`, `s_crit_m`. | **6/6 (100%)** | `0/6` tipped, `case_disp = 0.31–1.59 mm`, `L3` clearance `6.71 mm`; **25 Hz open-loop ablation** smashes **`5/6` bottles (`94.0°` tilt, `192 mm` scatter)**; **unbraced ablation** drags the case `15.5 mm` (`0.002 mm` latch travel). |
| **`g1_planetary_gearbox`** | `Q1_Geometry` | **Passive 1-DoF pivoting trunnion** planetary gearbox (`0°..+25°`, `< 1.0 N` breakaway) with 2 pre-installed idlers + 1 open carrier pin (`m = 4.5 mm`, `0.90 mm` backlash, guaranteed tooth-on-tooth clash). Hidden `theta_sun`, unknown tooth phase. | **6/6 (100%)** | Wobble demo (`5.85°`) → Left clamp (`drum_tilt = 0.001°`) → Right Peck-Index flush mesh (`axial_err = 0.006 mm`, `pos_err = 0.204 mm`); **unbraced ablation** tips entire gearbox **`+25.00°`** onto its trunnion stop; **no-search ablation** jams on tooth crests (`14.00 mm`). |
| **`f1_fairing_hex_fastener`** | `Q2_Fitting` | **Fully enclosed** racing-red superbike fairing + dark engine-bay cavity + optical light-seal skirt (`0 / 9,210` rays leaked) hiding 1 true `16 mm` rear hex weld-nut vs 2 smooth `Ø12.8 mm` blank cups across **3 pixel-identical vertical holes** above a braided brake hose (`≤ 2.5 N`). Real 1 kHz self-locking helical thread (`2.5` full turns = `900°`). | **6/6 (100%)** | Left blind-probes all 3 holes (`+0.74` vs `-0.50` Track-1 tactile score, `0.0 N` brake contact) → Right screws flanged hex bolt **`2.50–2.58` full turns** flush (`0.00°` axis err, `1.48 mm` retention @ `15 N`); **wrong-hole ablation** spins uselessly (`0.0` turns, `14 mm` proud) & yanks out `48.7 mm`. |
| **`f5_blind_dovetail_wedge`** | `Q2_Fitting` | Warm golden-oak mortise beam with **single unmirrored exterior USD** (`0.000` pixel diff across `slide_dir ∈ {-1, +1}`), bold symmetric brass-inlaid trapezoidal mouth, pale maple tenon & crimson/brass chevron locking wedge. | **6/6 (100%)** | Blind tactile probe discovers open side (`±38.4–39.6 mm`) → crimson wedge seats flush (`0.14 mm`, `12.82 N`) → `20 N` pull-out holds at `3.76 mm < 5.0 mm`; **unkeyed ablation** visibly ejects the maple tenon **`220.6 mm`** across the optical bench. |
| **`g7_maxwell_mount`** | `Q1_Geometry` | Canary kinematic Maxwell optical mount (`3×` steel balls into `V`-grooves) with telescoping post height randomization. | **9/9 (100%)** | `pos_err = 0.002–0.003 mm`, `rot_err = 0.000–0.001°`, `t_roll_rendered = 90.96 s`. |

> **Quadrant Coverage Status**: The 4 redesigned flagship tasks establish showcase-grade physical & visual standards for **Q1 Geometry (`G1`)**, **Q2 Fitting (`F1`, `F5`)**, and **Q3 Force (`C4`)**; **Q4 Probing** representative tasks + Shenghan-inspired demos are scheduled next upon sign-off of these 4 showcases.

### Studio Split-Screen Showcase Composition (`FAIL` vs `SUCCESS`)

```bash
# Record matched L3 real Isaac Sim 6.2 RTX (FAIL, SUCCESS) HDF5 pair on a single GPU
unset CUDA_VISIBLE_DEVICES
/data/bupt/IsaacLab/.venv/bin/python scripts/run_showcase_pairs.py \
    --task c4_overcenter_latch_vial --device cuda:5 --render-backend isaac_rtx --out-dir outputs/v2_rtx_showcase

# Compose 1920x1080 side-by-side FAIL vs SUCCESS H.264 showcase video
python scripts/make_showcase_video.py \
    --fail-hdf5 outputs/v2_rtx_showcase/c4_L3_fail.hdf5 \
    --success-hdf5 outputs/v2_rtx_showcase/c4_L3_success.hdf5 \
    --out-mp4 outputs/v2_rtx_showcase/c4_showcase_split.mp4 \
    --title "C4 · Unbolted Snap-Latch Lab Case & 6-Vial Glassware Rack" --quadrant "Q3 FORCE" \
    --prompt "Hold the steel instrument case steady and pull the red latch open without knocking over the reagent bottles behind it."
```

## Quickstart on `pku-l40`

> **CRITICAL Isaac Sim 6.2 Multi-GPU Note**: Do **NOT** export `CUDA_VISIBLE_DEVICES` when running Isaac Sim 6.2 RTX (it breaks Vulkan-to-CUDA GPU matching on multi-GPU hosts). Keep `CUDA_VISIBLE_DEVICES` unset and select a healthy GPU via `--device cuda:1` (skip known faulty slots `3` and `4`; when running multiple RTX jobs concurrently, leave `cuda:0` free for shared `cuRobo v0.9.0` planner contexts).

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
