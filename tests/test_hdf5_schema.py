"""Verify LeRobot-style HDF5 recorder schema (Option B: strictly 7 raw cameras, no SGBM) & GelSight Mini optical RGB."""

from __future__ import annotations

import tempfile
from pathlib import Path

import h5py
import numpy as np

from roboexact.core.contracts import ActionPacket, CameraFrameBundle, ObservationPacket, TactileBundle
from roboexact.io.hdf5_recorder import HDF5EpisodeRecorder, inspect_hdf5_episode
from roboexact.tactile.causal_tracks import render_gelsight_mini_optical_rgb
from roboexact.tasks.base_task import TaskEvalStatus


def test_gelsight_mini_optical_rgb_fluted_contrast():
    """Verify high-res 240x180 3-LED optical RGB reacts vividly to fluted stem indentation & shear."""
    depth_flat = np.zeros((4, 17, 24), dtype=np.float32)
    flow_flat = np.zeros((4, 17, 24, 2), dtype=np.float32)
    rgb_flat = render_gelsight_mini_optical_rgb(depth_flat, flow_flat, out_hw=(180, 240))
    assert rgb_flat.shape == (4, 180, 240, 3) and rgb_flat.dtype == np.uint8

    # Simulate fluted indentation on pad 2
    depth_contact = np.zeros((4, 17, 24), dtype=np.float32)
    x = np.linspace(-1.0, 1.0, 24, dtype=np.float32)[None, :]
    depth_contact[2] = 0.0012 * (0.5 + 0.5 * np.sin(3.0 * np.pi * x))
    flow_contact = np.zeros((4, 17, 24, 2), dtype=np.float32)
    flow_contact[2, ..., 0] = 0.0004
    rgb_contact = render_gelsight_mini_optical_rgb(depth_contact, flow_contact, out_hw=(180, 240))
    assert rgb_contact.shape == (4, 180, 240, 3)
    diff = float(np.abs(rgb_contact[2].astype(float) - rgb_flat[2].astype(float)).mean())
    assert diff > 10.0, f"Expected vivid 3-LED optical shading contrast on fluted indentation, got mean diff={diff:.2f}"

    # Verify pure Y-shear (d=0, fx=0, fy!=0) still advects silicone markers
    flow_y_only = np.zeros((4, 17, 24, 2), dtype=np.float32)
    flow_y_only[1, ..., 1] = 0.0008
    rgb_y = render_gelsight_mini_optical_rgb(depth_flat, flow_y_only, out_hw=(180, 240))
    assert float(np.abs(rgb_y[1].astype(float) - rgb_flat[1].astype(float)).mean()) > 1.0, "Pure Y-shear failed to advect markers"


def test_spectral_r_tactile_depth_polarity():
    """Verify GelSight Mini depth colormap strictly follows near=blue, far=red."""
    from scripts.replay_hdf5_rerun import colorize_tactile_depth_spectral_r

    d = np.zeros((17, 24), dtype=np.float32)
    d[:, :12] = 0.0007  # Deep indentation -> closest to GelSight camera -> BLUE (near)
    d[:, 12:] = 0.0     # Flat resting gel -> farthest from camera -> RED (far)
    rgb = colorize_tactile_depth_spectral_r(d, vmax_mm=0.70, out_hw=(180, 240))
    near_px = rgb[90, 30].astype(float)
    far_px = rgb[90, 210].astype(float)
    assert near_px[2] > near_px[0], f"Deep indentation (near) must be blue, got RGB={near_px}"
    assert far_px[0] > far_px[2], f"Zero indentation (far) must be red, got RGB={far_px}"


def test_hdf5_option_b_7raw_schema_roundtrip():
    """Verify HDF5 stores strictly 7 raw commercial cameras (NO OpenCV SGBM depth) + 4 tactile tracks."""
    with tempfile.TemporaryDirectory() as td:
        h5_path = Path(td) / "ep_test.hdf5"
        rec = HDF5EpisodeRecorder(
            out_path=h5_path,
            task_id="g7_maxwell_mount",
            difficulty="L1",
            seed=123,
            calibration={"camera_option": "Option_B"},
            render_backend="isaac_rtx",
        )
        for step in range(3):
            cams = CameraFrameBundle(
                head_rgb=np.full((480, 848, 3), step * 20, dtype=np.uint8),
                head_ir_left=np.full((480, 848), 100 + step, dtype=np.uint8),
                head_ir_right=np.full((480, 848), 100 + step, dtype=np.uint8),
                head_depth_sgm=np.ones((480, 848), dtype=np.float32),  # Must be IGNORED by Option B HDF5!
                head_depth_gt=np.ones((480, 848), dtype=np.float32),   # Must be IGNORED by Option B HDF5!
                head_imu_accel_gyro=np.array([0, 0, -9.81, 0, 0, 0], dtype=np.float32),
                left_wrist_rgb_left=np.zeros((480, 848, 3), dtype=np.uint8),
                left_wrist_rgb_right=np.zeros((480, 848, 3), dtype=np.uint8),
                right_wrist_rgb_left=np.zeros((480, 848, 3), dtype=np.uint8),
                right_wrist_rgb_right=np.zeros((480, 848, 3), dtype=np.uint8),
            )
            tac = TactileBundle(
                tactile_rgb_fov=np.zeros((4, 180, 240, 3), dtype=np.uint8),
                tactile_depth_fov=np.zeros((4, 17, 24), dtype=np.float32),
                marker_flow_fov=np.zeros((4, 17, 24, 2), dtype=np.float32),
                est_force_w=np.zeros((4, 3), dtype=np.float32),
                est_torque_w=np.zeros((4, 3), dtype=np.float32),
                est_slip_ratio=np.zeros((4,), dtype=np.float32),
                oracle_force_w_25hz=np.zeros((4, 3), dtype=np.float32),
                oracle_torque_w_25hz=np.zeros((4, 3), dtype=np.float32),
                oracle_slip_ratio_25hz=np.zeros((4,), dtype=np.float32),
                oracle_pressure_map_25hz=np.zeros((4, 24, 32), dtype=np.float32),
                oracle_force_w_250hz=np.zeros((10, 4, 3), dtype=np.float32),
                oracle_torque_w_250hz=np.zeros((10, 4, 3), dtype=np.float32),
                oracle_slip_ratio_250hz=np.zeros((10, 4), dtype=np.float32),
                full_tactile_rgb=np.zeros((4, 24, 32, 3), dtype=np.uint8),
                full_tactile_depth=np.zeros((4, 24, 32), dtype=np.float32),
            )
            obs = ObservationPacket(
                sim_time_s=step * 0.04,
                step_index=step + 1,
                q_left=np.zeros(7, dtype=np.float32),
                qd_left=np.zeros(7, dtype=np.float32),
                q_right=np.zeros(7, dtype=np.float32),
                qd_right=np.zeros(7, dtype=np.float32),
                gripper_width_left_m=0.068,
                gripper_width_right_m=0.036,
                ee_pose_left_w=np.zeros(7, dtype=np.float32),
                ee_pose_right_w=np.zeros(7, dtype=np.float32),
                native_joint_torque_left_1khz=np.zeros((40, 7), dtype=np.float32),
                native_joint_torque_right_1khz=np.zeros((40, 7), dtype=np.float32),
                est_wrist_wrench_left_1khz=np.zeros((40, 6), dtype=np.float32),
                est_wrist_wrench_right_1khz=np.zeros((40, 6), dtype=np.float32),
                tactile=tac,
                cameras=cams,
            )
            act = ActionPacket(
                q_target_left=np.zeros(7, dtype=np.float32),
                q_target_right=np.zeros(7, dtype=np.float32),
                gripper_width_left_m=0.068,
                gripper_width_right_m=0.036,
                metadata={"phase": "GRASP"},
            )
            st = TaskEvalStatus(success=(step == 2), done=(step == 2), metrics={"pos_err_mm": 0.002, "custom_pullout_n": 15.0})
            rec.append_step(
                obs,
                act,
                st,
                tracked_body_poses=np.zeros((1, 7), dtype=np.float32),
                overview_rgb=np.zeros((480, 848, 3), dtype=np.uint8),
            )
        rec.finalize(success=True, final_metrics={"pos_err_mm": 0.002})

        info = inspect_hdf5_episode(h5_path)
        dsets = info["datasets"]
        assert info["attrs"]["steps"] == 3
        assert info["attrs"]["camera_option"] == "Option_B_7raw_D435i_2xD405_no_SGBM"
        # Verify strictly 7 raw commercial streams and ZERO OpenCV SGBM depth datasets
        expected_7 = [
            "observations/cameras/head_d435i/rgb",
            "observations/cameras/head_d435i/ir_left",
            "observations/cameras/head_d435i/ir_right",
            "observations/cameras/left_wrist_d405/rgb_left",
            "observations/cameras/left_wrist_d405/rgb_right",
            "observations/cameras/right_wrist_d405/rgb_left",
            "observations/cameras/right_wrist_d405/rgb_right",
        ]
        for k in expected_7:
            assert k in dsets, f"Missing raw camera stream {k}"
        assert "qa_spectator/overview_rgb" in dsets
        assert "eval/custom_pullout_n" in dsets
        for k in dsets:
            assert "sgm" not in k.lower() and "depth_gt" not in k.lower(), f"Forbidden derived depth dataset in Option B HDF5: {k}"
            if k.startswith("observations/cameras/"):
                assert "overview" not in k, "Spectator overview must stay isolated under qa_spectator/"
        assert dsets["observations/tactile/track1_rgb_fov"]["shape"] == [3, 4, 180, 240, 3]
