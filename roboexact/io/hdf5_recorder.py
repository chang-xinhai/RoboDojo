"""Standard LeRobot/HDF5 Complete Multi-Modal Episode Recorder for RoboExact.

Stores EVERY raw sensor stream per 25 Hz control tick directly into a single self-contained
`.hdf5` file with native chunked `(1, ...)` gzip-1 datasets (lossless uint8/float32 tensors):
  - Strictly 7 raw commercial camera streams (Option B — NO OpenCV SGBM depth):
      * Head D435i: `rgb`, `ir_left`, `ir_right`, `imu_accel_gyro`
      * Left Wrist D405: `rgb_left`, `rgb_right`
      * Right Wrist D405: `rgb_left`, `rgb_right`
  - All 4 GelSight Mini tactile pads (Track 1 high-res RGB + FOV depth + marker flow,
    Track 2 calibrated estimated wrench/slip, Track 3a 25 Hz oracle + pressure map,
    Track 3b 250 Hz sub-step oracle ring buffer)
  - Proprioception (18-DoF positions/velocities, TCP poses) + separated 1 kHz native FR3 joint
    torques vs estimated 6-axis wrist wrenches
  - Actions, phase labels, step-by-step evaluation metrics, tracked object 6D poses, and
    optional non-policy `qa_spectator/overview_rgb` for Rerun `.rrd` playback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np

from ..core.contracts import ActionPacket, ObservationPacket
from ..tasks.base_task import TaskEvalStatus


class HDF5EpisodeRecorder:
    """Streams an entire RoboExact episode into a clean, chunked, self-contained `.hdf5` file."""

    SCHEMA_VERSION = "roboexact_hdf5_v2.0"

    def __init__(
        self,
        out_path: str | Path,
        task_id: str,
        difficulty: str,
        seed: int,
        calibration: Optional[Dict[str, Any]] = None,
        render_backend: str = "isaac_rtx",
        compression: str = "gzip",
        compression_opts: int = 1,
    ) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.task_id = str(task_id)
        self.difficulty = str(difficulty)
        self.seed = int(seed)
        self.calibration = dict(calibration or {})
        self.render_backend = str(render_backend)
        self.compression = compression
        self.compression_opts = int(compression_opts)

        self._f: Optional[h5py.File] = h5py.File(str(self.out_path), "w")
        self._dsets: Dict[str, h5py.Dataset] = {}
        self._count: int = 0
        self._closed: bool = False

        self._f.attrs["schema_version"] = self.SCHEMA_VERSION
        self._f.attrs["task_id"] = self.task_id
        self._f.attrs["difficulty"] = self.difficulty
        self._f.attrs["seed"] = self.seed
        self._f.attrs["control_hz"] = 25.0
        self._f.attrs["physics_hz"] = 1000.0
        self._f.attrs["tactile_oracle_hz"] = 250.0
        self._f.attrs["camera_option"] = "Option_B_7raw_D435i_2xD405_no_SGBM"
        self._f.attrs["render_backend"] = self.render_backend
        self._f.attrs["robot_embodiment"] = "franka_fr3_duo_official_usd_gelsight_mini_4p25mm"
        self._f.attrs["calibration_json"] = json.dumps(self.calibration, default=str)

    def __enter__(self) -> "HDF5EpisodeRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _append(self, key: str, value: np.ndarray, *, compress: bool = False) -> None:
        assert self._f is not None and not self._closed
        arr = np.asarray(value)
        if key not in self._dsets:
            shape = (1,) + arr.shape
            maxshape = (None,) + arr.shape
            chunk_t = 1 if arr.nbytes >= 8192 else 64
            chunks = (chunk_t,) + arr.shape
            kwargs: Dict[str, Any] = {"shape": shape, "maxshape": maxshape, "chunks": chunks, "dtype": arr.dtype}
            if compress and self.compression:
                kwargs["compression"] = self.compression
                if self.compression == "gzip":
                    kwargs["compression_opts"] = self.compression_opts
            ds = self._f.create_dataset(key, **kwargs)
            ds[0] = arr
            self._dsets[key] = ds
        else:
            ds = self._dsets[key]
            idx = ds.shape[0]
            ds.resize(idx + 1, axis=0)
            ds[idx] = arr

    def append_step(
        self,
        obs: ObservationPacket,
        action: ActionPacket,
        status: TaskEvalStatus,
        tracked_body_poses: Optional[np.ndarray] = None,
        overview_rgb: Optional[np.ndarray] = None,
    ) -> None:
        """Append one complete 25 Hz tick of observations, actions, and eval telemetry."""
        # Timestamps
        self._append("timestamps/sim_time_s", np.float64(obs.sim_time_s))
        self._append("timestamps/step_index", np.int32(obs.step_index))

        # Proprioception & separated 1 kHz torque vs estimated wrist wrench
        self._append("observations/proprio/q_left", np.asarray(obs.q_left, dtype=np.float32))
        self._append("observations/proprio/qd_left", np.asarray(obs.qd_left, dtype=np.float32))
        self._append("observations/proprio/q_right", np.asarray(obs.q_right, dtype=np.float32))
        self._append("observations/proprio/qd_right", np.asarray(obs.qd_right, dtype=np.float32))
        self._append("observations/proprio/gripper_width_left_m", np.float32(obs.gripper_width_left_m))
        self._append("observations/proprio/gripper_width_right_m", np.float32(obs.gripper_width_right_m))
        self._append("observations/proprio/ee_pose_left_w", np.asarray(obs.ee_pose_left_w, dtype=np.float32))
        self._append("observations/proprio/ee_pose_right_w", np.asarray(obs.ee_pose_right_w, dtype=np.float32))
        self._append("observations/proprio/native_joint_torque_left_1khz", np.asarray(obs.native_joint_torque_left_1khz, dtype=np.float32))
        self._append("observations/proprio/native_joint_torque_right_1khz", np.asarray(obs.native_joint_torque_right_1khz, dtype=np.float32))
        self._append("observations/proprio/est_wrist_wrench_left_1khz", np.asarray(obs.est_wrist_wrench_left_1khz, dtype=np.float32))
        self._append("observations/proprio/est_wrist_wrench_right_1khz", np.asarray(obs.est_wrist_wrench_right_1khz, dtype=np.float32))

        # Strictly 7 raw commercial cameras (Option B — NO derived OpenCV SGBM depth!)
        cams = obs.cameras
        if cams is not None:
            if cams.head_rgb is not None:
                self._append("observations/cameras/head_d435i/rgb", cams.head_rgb, compress=True)
            if cams.head_ir_left is not None:
                self._append("observations/cameras/head_d435i/ir_left", cams.head_ir_left, compress=True)
            if cams.head_ir_right is not None:
                self._append("observations/cameras/head_d435i/ir_right", cams.head_ir_right, compress=True)
            if cams.head_imu_accel_gyro is not None:
                self._append("observations/cameras/head_d435i/imu_accel_gyro", np.asarray(cams.head_imu_accel_gyro, dtype=np.float32))
            if cams.left_wrist_rgb_left is not None:
                self._append("observations/cameras/left_wrist_d405/rgb_left", cams.left_wrist_rgb_left, compress=True)
            if cams.left_wrist_rgb_right is not None:
                self._append("observations/cameras/left_wrist_d405/rgb_right", cams.left_wrist_rgb_right, compress=True)
            if cams.right_wrist_rgb_left is not None:
                self._append("observations/cameras/right_wrist_d405/rgb_left", cams.right_wrist_rgb_left, compress=True)
            if cams.right_wrist_rgb_right is not None:
                self._append("observations/cameras/right_wrist_d405/rgb_right", cams.right_wrist_rgb_right, compress=True)

        # Tactile 4-pad GelSight Mini (Tracks 1, 2, 3a, 3b)
        tac = obs.tactile
        self._append("observations/tactile/track1_rgb_fov", np.asarray(tac.tactile_rgb_fov, dtype=np.uint8), compress=True)
        self._append("observations/tactile/track1_depth_fov_m", np.asarray(tac.tactile_depth_fov, dtype=np.float32), compress=True)
        self._append("observations/tactile/track1_marker_flow_m", np.asarray(tac.marker_flow_fov, dtype=np.float32), compress=True)
        self._append("observations/tactile/track2_est_force_w", np.asarray(tac.est_force_w, dtype=np.float32))
        self._append("observations/tactile/track2_est_torque_w", np.asarray(tac.est_torque_w, dtype=np.float32))
        self._append("observations/tactile/track2_est_slip", np.asarray(tac.est_slip_ratio, dtype=np.float32))
        self._append("observations/tactile/track3a_oracle_force_w_25hz", np.asarray(tac.oracle_force_w_25hz, dtype=np.float32))
        self._append("observations/tactile/track3a_oracle_torque_w_25hz", np.asarray(tac.oracle_torque_w_25hz, dtype=np.float32))
        self._append("observations/tactile/track3a_oracle_slip_25hz", np.asarray(tac.oracle_slip_ratio_25hz, dtype=np.float32))
        self._append("observations/tactile/track3a_oracle_pressure_pa", np.asarray(tac.oracle_pressure_map_25hz, dtype=np.float32), compress=True)
        self._append("observations/tactile/track3b_oracle_force_w_250hz", np.asarray(tac.oracle_force_w_250hz, dtype=np.float32))
        self._append("observations/tactile/track3b_oracle_torque_w_250hz", np.asarray(tac.oracle_torque_w_250hz, dtype=np.float32))
        self._append("observations/tactile/track3b_oracle_slip_250hz", np.asarray(tac.oracle_slip_ratio_250hz, dtype=np.float32))

        # Actions
        self._append("actions/q_target_left", np.asarray(action.q_target_left, dtype=np.float32))
        self._append("actions/q_target_right", np.asarray(action.q_target_right, dtype=np.float32))
        self._append("actions/gripper_width_left_m", np.float32(action.gripper_width_left_m))
        self._append("actions/gripper_width_right_m", np.float32(action.gripper_width_right_m))
        phase_str = str(action.metadata.get("phase", "")).encode("utf-8")[:32]
        self._append("actions/phase", np.bytes_(phase_str.ljust(32, b"\x00")))

        # Evaluation metrics & tracked rigid workpiece poses (records all numeric task metrics dynamically!)
        for mkey, mval in sorted(status.metrics.items()):
            if isinstance(mval, (bool, np.bool_)):
                self._append(f"eval/{mkey}", np.bool_(mval))
            elif isinstance(mval, (int, np.integer)):
                self._append(f"eval/{mkey}", np.int32(mval))
            elif isinstance(mval, (float, np.floating)):
                if mkey == "post_release_hold_ticks":
                    self._append(f"eval/{mkey}", np.int32(round(float(mval))))
                else:
                    self._append(f"eval/{mkey}", np.float32(mval))
        self._append("eval/success", np.bool_(status.success))
        if tracked_body_poses is not None and len(tracked_body_poses) > 0:
            self._append("eval/tracked_body_poses", np.asarray(tracked_body_poses, dtype=np.float32))

        # Strictly non-policy QA spectator camera
        if overview_rgb is not None:
            self._append("qa_spectator/overview_rgb", np.asarray(overview_rgb, dtype=np.uint8), compress=True)

        self._count += 1

    def finalize(self, success: bool, final_metrics: Optional[Dict[str, Any]] = None) -> Path:
        if self._f is not None and not self._closed:
            self._f.attrs["success"] = bool(success)
            self._f.attrs["steps"] = int(self._count)
            self._f.attrs["final_metrics_json"] = json.dumps(final_metrics or {}, default=str)
            self._f.flush()
            self._f.close()
            self._closed = True
        return self.out_path

    def close(self) -> None:
        if self._f is not None and not self._closed:
            self._f.attrs["steps"] = int(self._count)
            self._f.close()
            self._closed = True


def inspect_hdf5_episode(path: str | Path) -> Dict[str, Any]:
    """Return concise schema summary & metadata for a recorded RoboExact `.hdf5` episode."""
    info: Dict[str, Any] = {"path": str(path), "attrs": {}, "datasets": {}}
    with h5py.File(str(path), "r") as f:
        for k, v in f.attrs.items():
            info["attrs"][k] = v.item() if hasattr(v, "item") else v

        def _visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                info["datasets"][name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}

        f.visititems(_visit)
    return info
