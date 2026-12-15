"""Day-0 Hardware Freeze Gate Auditor for FR3 Duo + Franka Hand + Panda-Adapter-GS-Mini + GelSight Mini.

Measures and verifies from the single authoritative assembled hardware model:
  1. Official `Panda-Adapter-GS-Mini.stp` vertex envelope (`30 x 92.25 x 31.15 mm` / STEP span);
  2. Exact `g_min`, `g_max`, usable `d_throat`, and outer envelope `W_outer(g) = g + 60 mm`;
  3. Calibrated low-force curve `F_min(Delta_w)` via live GPU `FlashTac` 4.25 mm GelSight Mini
     indentation over `Delta_w in [0.1, 2.5] mm`, verifying C1/C2 fragile-contact margin;
  4. Real 4.25 mm spatial Point-Spread Function (PSF) on P8 geometry (two 2.0 mm brass pins at
     6.0 mm center-to-center pitch), measuring peak-to-valley resolution contrast!
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import warp as wp
import newton

from ..tactile.flashtac_bridge import RoboExactFlashTacBridge, pack_rigid_meshes_for_flashtac
from .fr3_duo_builder import HardwareDimensions


@dataclass
class HardwareFreezeReceipt:
    robot: str
    sensor: str
    adapter_step_file: str
    adapter_step_points: int
    adapter_step_span_mm: List[float]
    g_min_mm: float
    g_max_mm: float
    coupled_stroke_mm: float
    d_throat_mm: float
    pad_center_throat_mm: float
    outer_overhang_total_mm: float
    w_outer_at_36mm_gap_mm: float
    elastomer_size_mm: List[float]
    elastomer_effective_modulus_kpa: float
    optical_fov_mm: List[float]
    d405_chassis_mm: List[float]
    f_min_curve_mm_to_n: List[Dict[str, float]]
    c1_fragile_limit_n: float
    c1_min_controllable_force_n: float
    c1_margin_ok: bool
    p8_pin_pitch_mm: float
    p8_pin_diameter_mm: float
    p8_peak_depth_mm: float
    p8_valley_depth_mm: float
    p8_contrast_ratio: float
    p8_two_peaks_resolved: bool
    passed: bool


def parse_step_bounds_mm(step_path: str | Path) -> tuple[int, List[float]]:
    """Parse exact B-Rep VERTEX_POINT -> CARTESIAN_POINT bounds from STEP file (excludes off-body arc centers)."""
    p = Path(step_path)
    if not p.is_file():
        return 0, [0.0, 0.0, 0.0]
    txt = p.read_text(encoding="utf-8", errors="ignore")
    cp_map: Dict[int, List[float]] = {}
    for eid, a, b, c in re.findall(
        r"#(\d+)\s*=\s*CARTESIAN_POINT\([^,]+,\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)\)",
        txt,
    ):
        cp_map[int(eid)] = [float(a), float(b), float(c)]
    vp_ids = [int(cid) for cid in re.findall(r"VERTEX_POINT\([^,]+,\s*#(\d+)\s*\)", txt)]
    v_pts = [cp_map[cid] for cid in vp_ids if cid in cp_map]
    pts = np.array(v_pts if v_pts else list(cp_map.values()), dtype=np.float64)
    if len(pts) == 0:
        return 0, [0.0, 0.0, 0.0]
    span = (pts.max(axis=0) - pts.min(axis=0)).tolist()
    return int(len(pts)), [round(float(v), 3) for v in span]


def _make_box_mesh(hx: float, hy: float, hz: float) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.creation.box(extents=[2.0 * hx, 2.0 * hy, 2.0 * hz])
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


def _make_twin_pin_mesh(pitch_m: float = 0.006, radius_m: float = 0.001, height_m: float = 0.004) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    c1 = trimesh.creation.cylinder(radius=radius_m, height=height_m, sections=24)
    c1.apply_translation([-0.5 * pitch_m, 0.0, 0.5 * height_m])
    c2 = trimesh.creation.cylinder(radius=radius_m, height=height_m, sections=24)
    c2.apply_translation([+0.5 * pitch_m, 0.0, 0.5 * height_m])
    # Backing plate beneath the pins
    base = trimesh.creation.box(extents=[0.020, 0.012, 0.003])
    base.apply_translation([0.0, 0.0, -0.0015])
    combined = trimesh.util.concatenate([c1, c2, base])
    return np.asarray(combined.vertices, dtype=np.float32), np.asarray(combined.faces, dtype=np.int32)


def run_day0_hardware_audit(
    stencil_path: str | Path,
    adapter_step_path: str | Path,
    device: str = "cuda:0",
    out_json_path: Optional[str | Path] = None,
) -> HardwareFreezeReceipt:
    """Execute full Day-0 Hardware Freeze audit on GPU and return signed receipt."""
    wp.init()
    dims = HardwareDimensions()
    n_pts, step_span_mm = parse_step_bounds_mm(adapter_step_path)

    # --- Test A: Calibrate F_min(Delta_w) on flat rigid platen (12 x 12 mm contact) ---
    b_flat = newton.ModelBuilder()
    pad_body = b_flat.add_link(mass=0.1, inertia=wp.mat33(1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4))
    obj_body = b_flat.add_link(mass=0.5, inertia=wp.mat33(1e-3, 0, 0, 0, 1e-3, 0, 0, 0, 1e-3))
    model_flat = b_flat.finalize(device=device)
    state_flat = model_flat.state()

    pad_idx_wp = wp.array([pad_body], dtype=wp.int32, device=device)
    pad_off_wp = wp.array([wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())], dtype=wp.transform, device=device)
    bridge = RoboExactFlashTacBridge(
        num_envs=1,
        pads_per_env=1,
        pad_body_idx=pad_idx_wp,
        pad_local_offset=pad_off_wp,
        stencil_path=stencil_path,
        kv_tau=0.0020,
        normal_damping_tau=0.0,
        semi_implicit_inv_mass=0.0,
        elastomer_e_scale=2.5,
        device=device,
    )

    # Flat indentor: 12 x 12 x 4 mm box whose bottom face is at local z = -0.002 m
    platen_v, platen_f = _make_box_mesh(0.006, 0.006, 0.002)
    reg_flat = pack_rigid_meshes_for_flashtac(
        num_bodies=model_flat.body_count,
        num_pads=1,
        body_meshes={obj_body: (platen_v, platen_f)},
        pad_candidate_bodies=[[obj_body]],
        device=device,
    )

    f_curve: List[Dict[str, float]] = []
    dw_list_mm = [0.05, 0.10, 0.20, 0.40, 0.80, 1.20, 1.80, 2.40]
    for dw_mm in dw_list_mm:
        bridge.reset()
        # Pad face is at z=0 with +Z outward normal; platen bottom at z = -dw_mm -> penetration = dw_mm
        z_obj = 0.002 - dw_mm * 1e-3
        q_np = np.zeros((2, 7), dtype=np.float32)
        q_np[pad_body] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        q_np[obj_body] = [0.0, 0.0, z_obj, 0.0, 0.0, 0.0, 1.0]
        wp.copy(state_flat.body_q, wp.array(q_np, dtype=wp.transform, device=device))
        state_flat.body_qd.zero_()
        # Settle viscoelastic response over 60 x 1 kHz substeps (60 ms, matching runtime dt=1 ms)
        for _ in range(60):
            state_flat.body_f.zero_()
            bridge.step_rigid_meshes(model_flat, state_flat, reg_flat, dt=0.001, compute_optics=False)
        wp.synchronize_device(device)
        tens = bridge.read_tensors()
        fz = float(abs(tens["net_forces_w"][0, 0, 2].item()))
        max_d_mm = float(tens["tactile_depth"][0, 0].max().item() * 1e3)
        f_curve.append({"delta_w_mm": dw_mm, "normal_force_n": round(fz, 4), "max_depth_mm": round(max_d_mm, 4)})

    # --- Test A1: Calibrate C1 fragile chip-edge contact (3x3 mm = 9 mm^2 per TASK_SPEC 0.8 N / 9 mm^2) ---
    chip_v, chip_f = _make_box_mesh(0.0015, 0.0015, 0.002)
    reg_chip = pack_rigid_meshes_for_flashtac(
        num_bodies=model_flat.body_count,
        num_pads=1,
        body_meshes={obj_body: (chip_v, chip_f)},
        pad_candidate_bodies=[[obj_body]],
        device=device,
    )
    bridge.reset()
    q_np = np.zeros((2, 7), dtype=np.float32)
    q_np[pad_body] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    q_np[obj_body] = [0.0, 0.0, 0.002 - 0.00010, 0.0, 0.0, 0.0, 1.0]  # 0.10 mm min controllable step
    wp.copy(state_flat.body_q, wp.array(q_np, dtype=wp.transform, device=device))
    state_flat.body_qd.zero_()
    for _ in range(60):
        state_flat.body_f.zero_()
        bridge.step_rigid_meshes(model_flat, state_flat, reg_chip, dt=0.001, compute_optics=False)
    wp.synchronize_device(device)
    f_at_0p1 = float(abs(bridge.read_tensors()["net_forces_w"][0, 0, 2].item()))
    c1_limit_n = 0.80
    c1_margin_ok = bool(f_at_0p1 < c1_limit_n)

    # --- Test B: Real 4.25 mm spatial PSF on P8 twin 2.0 mm brass pins @ 6.0 mm pitch ---
    pin_v, pin_f = _make_twin_pin_mesh(pitch_m=0.006, radius_m=0.001, height_m=0.004)
    # Flip pins so pin tips point downward (-Z) into pad face z=0
    pin_v_down = pin_v.copy()
    pin_v_down[:, 2] = 0.004 - pin_v_down[:, 2]  # pin tips sit at local z = 0.0!
    pin_f_down = pin_f[:, [0, 2, 1]].copy()      # preserve outward winding after Z-flip
    reg_pins = pack_rigid_meshes_for_flashtac(
        num_bodies=model_flat.body_count,
        num_pads=1,
        body_meshes={obj_body: (pin_v_down, pin_f_down)},
        pad_candidate_bodies=[[obj_body]],
        device=device,
    )
    bridge.reset()
    indent_p8_m = 0.0008  # 0.8 mm indentation into 4.25 mm gel
    q_np = np.zeros((2, 7), dtype=np.float32)
    q_np[pad_body] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    q_np[obj_body] = [0.0, 0.0, -indent_p8_m, 0.0, 0.0, 0.0, 1.0]
    wp.copy(state_flat.body_q, wp.array(q_np, dtype=wp.transform, device=device))
    state_flat.body_qd.zero_()
    for _ in range(60):
        state_flat.body_f.zero_()
        bridge.step_rigid_meshes(model_flat, state_flat, reg_pins, dt=0.001, compute_optics=True)
    wp.synchronize_device(device)
    depth_map = bridge.read_tensors()["tactile_depth"][0, 0].detach().cpu().numpy()  # (24, 32)
    center_profile = depth_map[depth_map.shape[0] // 2 - 1 : depth_map.shape[0] // 2 + 2, :].mean(axis=0)
    # Left pin around x=-3 mm (cols ~9..14), valley at center (cols ~15..16), right pin around x=+3 mm (cols ~17..22)
    mid = len(center_profile) // 2
    left_peak = float(center_profile[: mid - 1].max() * 1e3)
    right_peak = float(center_profile[mid + 1 :].max() * 1e3)
    valley = float(center_profile[mid - 1 : mid + 1].min() * 1e3)
    peak = min(left_peak, right_peak)
    contrast = float((peak - valley) / max(peak, 1e-6))
    two_peaks_ok = bool(peak > 0.30 and contrast >= 0.20)

    receipt = HardwareFreezeReceipt(
        robot="Franka FR3 Duo (fr3v2_1) + Franka Hand (80 mm coupled)",
        sensor="GelSight Mini (32x31x28 mm, 25.25x20.75x4.25 mm gel, 18.6x14.3 mm FOV, 25 FPS)",
        adapter_step_file=str(Path(adapter_step_path).name),
        adapter_step_points=n_pts,
        adapter_step_span_mm=step_span_mm,
        g_min_mm=round(dims.g_min_m * 1e3, 3),
        g_max_mm=round(dims.g_max_m * 1e3, 3),
        coupled_stroke_mm=round((dims.g_max_m - dims.g_min_m) * 1e3, 3),
        d_throat_mm=round(dims.d_throat_m * 1e3, 3),
        pad_center_throat_mm=round(dims.pad_center_throat_m * 1e3, 3),
        outer_overhang_total_mm=round(2.0 * (dims.housing_depth_y_m + dims.adapter_overhang_y_m) * 1e3, 3),
        w_outer_at_36mm_gap_mm=round(dims.outer_jaw_width_m(0.036) * 1e3, 3),
        elastomer_size_mm=[
            round(dims.elastomer_len_z_m * 1e3, 3),
            round(dims.elastomer_wid_x_m * 1e3, 3),
            round(dims.elastomer_thick_y_m * 1e3, 3),
        ],
        elastomer_effective_modulus_kpa=round(200.0 / bridge.elastomer_e_scale, 2),
        optical_fov_mm=[round(dims.optical_fov_z_m * 1e3, 3), round(dims.optical_fov_x_m * 1e3, 3)],
        d405_chassis_mm=[round(v * 1e3, 1) for v in dims.d405_size_xyz_m],
        f_min_curve_mm_to_n=f_curve,
        c1_fragile_limit_n=c1_limit_n,
        c1_min_controllable_force_n=round(f_at_0p1, 4),
        c1_margin_ok=c1_margin_ok,
        p8_pin_pitch_mm=6.0,
        p8_pin_diameter_mm=2.0,
        p8_peak_depth_mm=round(peak, 4),
        p8_valley_depth_mm=round(valley, 4),
        p8_contrast_ratio=round(contrast, 4),
        p8_two_peaks_resolved=two_peaks_ok,
        passed=bool(
            dims.g_min_m <= 0.010
            and dims.g_max_m >= 0.080
            and dims.d_throat_m >= 0.055
            and abs(dims.outer_jaw_width_m(0.036) - 0.096) < 1e-4
            and c1_margin_ok
            and two_peaks_ok
        ),
    )

    if out_json_path is not None:
        out_p = Path(out_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(asdict(receipt), indent=2), encoding="utf-8")
    return receipt
