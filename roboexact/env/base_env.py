"""Unified RoboExact Environment Engine (Newton 1.6.1 MJWarp + FlashTac 4.25mm + 7-Cam Rig + Dual-Clock).

Provides one clean, RoboDojo-inspired modular benchmark environment that every task plugs into:
  - Physics: NVIDIA Newton 1.6.1 `SolverMuJoCo` (MJWarp 3.12) at 1000 Hz (1 ms substeps, CUDA Graph captured)
  - Tactile: `RoboExactFlashTacBridge` (`4.25 mm` GelSight Mini `ingest_rigid_mesh` + exact two-way
    `state.body_f` scatter with zero MJWarp double-counting!) + 4-condition causal tracks
  - Force/Torque: Strictly separated `1 kHz` native FR3 14-axis joint torques vs estimated 6-axis wrist wrench
  - Vision: 7-viewport authentic `D435i` + `2x D405 (locked 848x480)` real Isaac Sim 6.2 RTX renderer (Option B: strictly 7 raw commercial streams)
  - Latency: Deterministic `T0 (0ms) / T1 (50ms) / T2 (250ms) / T3 (1000ms)` delay queue (NO env-side guard!)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import warp as wp
import newton
from newton.solvers import SolverMuJoCo

from ..camera.rig_specs import CommercialCameraRigSpec
from ..camera.rtx_renderer import CommercialCameraRenderer
from ..core.contracts import ActionPacket, ObservationPacket, VisibleStateProxy
from ..core.latency_clock import DeterministicDelayQueue, LatencyClockConfig
from ..core.seeding import make_rng, seed_everything
from ..robot.fr3_duo_builder import (
    DEFAULT_HOME_Q_LEFT,
    DEFAULT_HOME_Q_RIGHT,
    FR3DuoBuildInfo,
    HardwareDimensions,
    add_fr3_duo_to_builder,
)
from ..robot.kinematics import FR3DuoMountSpec, make_fr3_duo_kinematics, quat_xyzw_to_matrix
from ..tactile.causal_tracks import CausalTactileRecorder
from ..tactile.flashtac_bridge import RoboExactFlashTacBridge, pack_rigid_meshes_for_flashtac
from ..tasks.base_task import RoboExactTask, TaskEvalStatus, TaskSceneArtifacts


def _default_stencil_path() -> str:
    env_dir = os.environ.get("FLASHTAC_STENCILS_DIR")
    if env_dir:
        cand = Path(env_dir) / "gelsight_mini_4p25mm_32x24_nu045.flashtac.npz"
        if cand.is_file():
            return str(cand)
    return str(
        Path(__file__).resolve().parents[2]
        / "assets"
        / "stencils"
        / "gelsight_mini_4p25mm_32x24_nu045.flashtac.npz"
    )


def _default_pattern_path() -> str:
    return str(Path(__file__).resolve().parents[2] / "env_cfg" / "camera" / "pattern" / "gemini335L.png")


@dataclass
class RoboExactEnvConfig:
    stencil_path: str = field(default_factory=_default_stencil_path)
    pattern_path: str = field(default_factory=_default_pattern_path)
    sensor_preset: str = "gelsight_mini_4p25mm"
    physics_hz: float = 1000.0
    control_hz: float = 25.0
    tactile_oracle_hz: float = 250.0
    mj_iterations: int = 40
    mj_ls_iterations: int = 32
    njmax: int = 4096
    nconmax: int = 2048
    use_cuda_graph: bool = True
    latency_preset: str = "T0"
    render_cameras: bool = True
    render_backend: str = "isaac_rtx"  # "isaac_rtx" (real Isaac Sim 6.2 RTX) | "warp_raycast" (CI fallback)
    include_overview_cam: bool = True  # Non-policy 3/4 QA studio camera for Rerun replay
    compute_sgm_depth: bool = False    # Option B default: strictly 7 raw commercial streams (NO OpenCV SGBM)
    enable_housing_collision: bool = True
    flashtac_kv_tau: float = 0.0020
    flashtac_normal_damping_tau: float = 0.0
    flashtac_semi_implicit_inv_mass: float = 0.0
    flashtac_elastomer_e_scale: float = 2.5  # Real commercial GelSight Mini Shore 00-20: E = 200kPa/2.5 = 80 kPa
    device: str = "cuda:0"


class RoboExactEnv:
    """Authoritative single-environment RoboExact benchmark runner."""

    def __init__(self, task: RoboExactTask, cfg: Optional[RoboExactEnvConfig] = None) -> None:
        self.task = task
        self.cfg = cfg or RoboExactEnvConfig()
        self.substeps = max(1, int(round(self.cfg.physics_hz / self.cfg.control_hz)))
        self.tactile_samples_per_tick = max(1, int(round(self.cfg.tactile_oracle_hz / self.cfg.control_hz)))
        self.tactile_sample_stride = max(1, self.substeps // self.tactile_samples_per_tick)
        self.dt_substep = 1.0 / float(self.cfg.physics_hz)
        self.dt_control = self.substeps * self.dt_substep

        self.mount_spec = FR3DuoMountSpec()
        self.dims = HardwareDimensions()
        self.kin = make_fr3_duo_kinematics(self.mount_spec)
        self.rig_spec = CommercialCameraRigSpec()

        self.latency_cfg = LatencyClockConfig(preset=self.cfg.latency_preset, control_dt_s=self.dt_control)
        self._action_delay: DeterministicDelayQueue[ActionPacket] = DeterministicDelayQueue(self.latency_cfg.delay_steps)
        self._tactile_recorder = CausalTactileRecorder(
            num_pads=4,
            substeps_per_tick=self.tactile_samples_per_tick,
            E_pa=2.0e5 / float(self.cfg.flashtac_elastomer_e_scale),
        )

        # Populated on reset()
        self.model: Optional[newton.Model] = None
        self.state_0: Optional[newton.State] = None
        self.state_1: Optional[newton.State] = None
        self.control: Optional[newton.Control] = None
        self.pipeline: Optional[newton.CollisionPipeline] = None
        self.contacts: Optional[newton.Contacts] = None
        self.solver_mjc: Optional[SolverMuJoCo] = None
        self.robot_info: Optional[FR3DuoBuildInfo] = None
        self.scene_artifacts: Optional[TaskSceneArtifacts] = None
        self.tactile_bridge: Optional[RoboExactFlashTacBridge] = None
        self.mesh_registry = None
        self.renderer: Optional[CommercialCameraRenderer] = None
        self.isaac_renderer = None
        self.last_overview_rgb: Optional[np.ndarray] = None
        self._rng: np.random.Generator = make_rng(0)
        self._step_index: int = 0
        self._sim_time_s: float = 0.0
        self._last_obs: Optional[ObservationPacket] = None
        self._step_graph = None
        self._ww_ring_wp: Optional[wp.array] = None
        self._st_ring_wp: Optional[wp.array] = None
        self._ww_src_wp: Optional[wp.array] = None
        self._st_src_wp: Optional[wp.array] = None
        self._capture_allowed: bool = False

    def reset(self, seed: int = 0) -> Tuple[ObservationPacket, VisibleStateProxy]:
        """Deterministically rebuild scene for `seed`, settle initial state, and return initial obs + proxy."""
        wp.init()
        seed_everything(seed)
        self._rng = make_rng(seed)
        self._step_index = 0
        self._sim_time_s = 0.0
        self._step_graph = None
        self._capture_allowed = False
        self._tactile_recorder.reset()

        builder = newton.ModelBuilder()
        builder.add_ground_plane()

        # Workbench table (top at z = 0.75 m)
        table_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu=0.65, has_shape_collision=True, has_particle_collision=False
        )
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(0.35, 0.0, 0.73), wp.quat_identity()),
            hx=0.55,
            hy=0.70,
            hz=0.02,
            cfg=table_cfg,
        )
        table_vis = [
            {
                "body": -1,
                "kind": "box",
                "local_xyz": (0.35, 0.0, 0.73),
                "half": (0.55, 0.70, 0.02),
                "color": (0.76, 0.78, 0.80),
                "ir_albedo": 0.65,
            }
        ]

        self.robot_info = add_fr3_duo_to_builder(
            builder,
            mount_spec=self.mount_spec,
            dims=self.dims,
            home_q_left=DEFAULT_HOME_Q_LEFT,
            home_q_right=DEFAULT_HOME_Q_RIGHT,
            init_gap_left_m=0.068,
            init_gap_right_m=0.068,
            enable_housing_collision=self.cfg.enable_housing_collision,
        )

        self.scene_artifacts = self.task.build_scene(builder, self.robot_info, self._rng)
        self.model = builder.finalize(device=self.cfg.device)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()

        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_1)
        wp.copy(self.control.joint_target_q, self.model.joint_q)

        self.solver_mjc = SolverMuJoCo(
            self.model,
            njmax=self.cfg.njmax,
            nconmax=self.cfg.nconmax,
            iterations=self.cfg.mj_iterations,
            ls_iterations=self.cfg.mj_ls_iterations,
            solver="cg",
        )
        # Authentic Franka FR3 internal gravity compensation mapped explicitly via Newton->MuJoCo body table!
        if hasattr(self.solver_mjc, "mjw_model") and hasattr(self.solver_mjc.mjw_model, "body_gravcomp"):
            gc = self.solver_mjc.mjw_model.body_gravcomp.numpy().copy()
            gc[...] = 0.0
            robot_set = set(int(b) for b in self.robot_info.robot_body_ids)
            tracked_set = set(int(b) for b in self.scene_artifacts.tracked_body_ids)
            mjc_to_nw = self.solver_mjc.mjc_body_to_newton.numpy()
            if mjc_to_nw.ndim == 2:
                mjc_to_nw = mjc_to_nw[0]
            assert len(mjc_to_nw) == gc.shape[-1], f"mjc_body_to_newton length mismatch: {len(mjc_to_nw)} vs {gc.shape[-1]}"
            for mjc_i, nw_i in enumerate(mjc_to_nw):
                nw_id = int(nw_i)
                if nw_id in robot_set:
                    gc[..., mjc_i] = 1.0
                if nw_id in tracked_set:
                    assert float(np.max(np.abs(gc[..., mjc_i]))) == 0.0, (
                        f"Workpiece body {nw_id} (mjc {mjc_i}) must NEVER receive robot gravity compensation!"
                    )
            wp.copy(
                self.solver_mjc.mjw_model.body_gravcomp,
                wp.array(gc, dtype=wp.float32, device=self.cfg.device),
            )

        self.task.after_reset_hook(self.model, self.state_0, self.solver_mjc)

        # Initialize FlashTac 4.25 mm GelSight Mini bridge over the 4 finger pads
        pad_body_wp = wp.array(self.robot_info.pad_body_ids, dtype=wp.int32, device=self.cfg.device)
        pad_off_wp = wp.array(self.robot_info.pad_local_offsets, dtype=wp.transform, device=self.cfg.device)
        if self.tactile_bridge is None:
            self.tactile_bridge = RoboExactFlashTacBridge(
                num_envs=1,
                pads_per_env=4,
                pad_body_idx=pad_body_wp,
                pad_local_offset=pad_off_wp,
                stencil_path=self.cfg.stencil_path,
                sensor_preset=self.cfg.sensor_preset,
                kv_tau=self.cfg.flashtac_kv_tau,
                normal_damping_tau=self.cfg.flashtac_normal_damping_tau,
                semi_implicit_inv_mass=self.cfg.flashtac_semi_implicit_inv_mass,
                elastomer_e_scale=self.cfg.flashtac_elastomer_e_scale,
                device=self.cfg.device,
            )
        else:
            self.tactile_bridge.pad_body_idx = pad_body_wp
            self.tactile_bridge.pad_local_offset = pad_off_wp
            self.tactile_bridge.reset()
            self.tactile_bridge.randomize_elastomer_params(E_scale=float(self.cfg.flashtac_elastomer_e_scale))

        self.mesh_registry = pack_rigid_meshes_for_flashtac(
            num_bodies=self.model.body_count,
            num_pads=4,
            body_meshes=self.scene_artifacts.tactile_body_meshes,
            pad_candidate_bodies=self.scene_artifacts.pad_candidate_bodies,
            device=self.cfg.device,
        )

        # Persistent ZERO-COPY Warp views directly into FlashTac's live contiguous output tensors (CUDA Graph safe!)
        # Record all `self.substeps` (40 = true 1 kHz) per 40 ms control tick; subsample 250 Hz for Track 3b.
        ww_live = self.tactile_bridge._raw["pad_wrench_world"]
        st_live = self.tactile_bridge._raw["slip_stats"]
        assert ww_live.is_contiguous() and st_live.is_contiguous(), "FlashTac live buffers must be contiguous"
        self._ww_src_wp = wp.from_torch(ww_live)
        self._st_src_wp = wp.from_torch(st_live)
        self._ww_ring_wp = wp.zeros((self.substeps, 4, 6), dtype=wp.float32, device=self.cfg.device)
        self._st_ring_wp = wp.zeros((self.substeps, 4, 4), dtype=wp.float32, device=self.cfg.device)

        self.last_overview_rgb = None
        if self.cfg.render_cameras:
            if self.cfg.render_backend == "isaac_rtx":
                from ..camera.isaac_rtx_renderer import IsaacSimRTXRenderer, TaskUSDAssetSpec

                self.isaac_renderer = IsaacSimRTXRenderer.get_or_create(
                    rig_spec=self.rig_spec,
                    mount_spec=self.mount_spec,
                    dims=self.dims,
                    pattern_path=self.cfg.pattern_path,
                    include_overview_cam=self.cfg.include_overview_cam,
                    device=self.cfg.device,
                )
                body_q_init = self.state_0.body_q.numpy()
                usd_specs = [
                    TaskUSDAssetSpec(**spec_dict)
                    for spec_dict in self.task.get_usd_assets(body_q_init, self.scene_artifacts.task_handles)
                ]
                self.isaac_renderer.set_task_assets(usd_specs)
                self.renderer = None
            else:
                all_vis = table_vis + self.robot_info.visual_shapes + self.scene_artifacts.visual_shapes
                self.renderer = CommercialCameraRenderer(
                    visual_shapes=all_vis,
                    rig_spec=self.rig_spec,
                    pattern_path=self.cfg.pattern_path,
                    backend=self.cfg.render_backend,
                    compute_sgm_depth=self.cfg.compute_sgm_depth,
                    device=self.cfg.device,
                )
                self.isaac_renderer = None
        else:
            self.renderer = None
            self.isaac_renderer = None

        # Settle initial contacts gently for 1 control tick (40 ms) with robot at home pose
        home_action = ActionPacket(
            q_target_left=DEFAULT_HOME_Q_LEFT.astype(np.float32),
            q_target_right=DEFAULT_HOME_Q_RIGHT.astype(np.float32),
            gripper_width_left_m=0.068,
            gripper_width_right_m=0.068,
        )
        self._action_delay.reset(home_action)
        # Run 1 eager settle tick to warm up all Warp/MJWarp/FlashTac buffers before CUDA Graph capture,
        # WITHOUT mutating task evaluation state or advancing episode RNG!
        self._capture_allowed = False
        obs, _ = self._step_impl(home_action, evaluate_task=False, use_rng=False)
        self._capture_allowed = bool(self.cfg.use_cuda_graph and (self.substeps % 2 == 0))
        self._step_index = 0
        self._sim_time_s = 0.0
        obs.step_index = 0
        obs.sim_time_s = 0.0
        body_q_np = self.state_0.body_q.numpy()
        proxy = self.task.get_visible_state_proxy(body_q_np)
        return obs, proxy

    def _apply_action_targets(self, action: ActionPacket) -> None:
        assert self.control is not None and self.robot_info is not None and self.model is not None
        ri = self.robot_info
        q_tgt = self.control.joint_target_q.numpy()
        q_tgt[ri.left_arm_q_slice] = np.asarray(action.q_target_left, dtype=np.float32).reshape(7)
        q_tgt[ri.right_arm_q_slice] = np.asarray(action.q_target_right, dtype=np.float32).reshape(7)
        qf_l = self.dims.finger_q_for_gap(action.gripper_width_left_m)
        qf_r = self.dims.finger_q_for_gap(action.gripper_width_right_m)
        q_tgt[ri.left_finger_q_slice] = np.array([qf_l, qf_l], dtype=np.float32)
        q_tgt[ri.right_finger_q_slice] = np.array([qf_r, qf_r], dtype=np.float32)
        wp.copy(self.control.joint_target_q, wp.array(q_tgt, dtype=wp.float32, device=self.cfg.device))

    def _run_substeps_loop(self) -> None:
        assert (
            self.model is not None
            and self.state_0 is not None
            and self.state_1 is not None
            and self.control is not None
            and self.contacts is not None
            and self.solver_mjc is not None
            and self.tactile_bridge is not None
            and self.mesh_registry is not None
            and self._ww_ring_wp is not None
            and self._st_ring_wp is not None
            and self._ww_src_wp is not None
            and self._st_src_wp is not None
        )
        for s in range(self.substeps):
            self.state_0.clear_forces()
            do_opt = s == self.substeps - 1
            self.tactile_bridge.step_rigid_meshes(
                model=self.model,
                state=self.state_0,
                mesh_registry=self.mesh_registry,
                dt=self.dt_substep,
                scatter_to_pad=True,
                scatter_to_obj=True,
                compute_optics=do_opt,
            )
            self.task.apply_substep_forces_wp(self.model, self.state_0, self.control, self.dt_substep)
            # SolverMuJoCo uses MJWarp native contacts (`use_mujoco_contacts=True`), avoiding redundant collision pass.
            self.solver_mjc.step(self.state_0, self.state_1, self.control, self.contacts, self.dt_substep)
            self.state_0, self.state_1 = self.state_1, self.state_0

            wp.copy(self._ww_ring_wp[s], self._ww_src_wp)
            wp.copy(self._st_ring_wp[s], self._st_src_wp)

    def step(self, action: ActionPacket) -> Tuple[ObservationPacket, TaskEvalStatus]:
        """Advance simulation by one 40 ms control tick (`substeps` MJWarp + FlashTac steps)."""
        return self._step_impl(action, evaluate_task=True, use_rng=True)

    def _step_impl(
        self,
        action: ActionPacket,
        *,
        evaluate_task: bool,
        use_rng: bool,
    ) -> Tuple[ObservationPacket, TaskEvalStatus]:
        assert (
            self.model is not None
            and self.state_0 is not None
            and self.state_1 is not None
            and self.control is not None
            and self.contacts is not None
            and self.solver_mjc is not None
            and self.robot_info is not None
            and self.tactile_bridge is not None
            and self.mesh_registry is not None
            and self._ww_ring_wp is not None
            and self._st_ring_wp is not None
        )

        # Deterministic dual-clock latency delay line
        applied_action = self._action_delay.push_and_pop(action)
        self._apply_action_targets(applied_action)

        ri = self.robot_info
        if self._capture_allowed:
            if self._step_graph is None:
                with wp.ScopedCapture(device=self.cfg.device) as cap:
                    self._run_substeps_loop()
                self._step_graph = cap.graph
            wp.capture_launch(self._step_graph)
        else:
            self._run_substeps_loop()

        wp.synchronize_device(self.cfg.device)
        # CRITICAL: call `read_tensors()` strictly AFTER physics synchronization so derived tensors
        # (`tactile_depth`, `pressure_pa`) are 100% phase-locked to post-step tick `t` (zero 40 ms lag)!
        tens = self.tactile_bridge.read_tensors()

        ww_all = self._ww_ring_wp.numpy().copy()  # (substeps, 4, 6)
        st_all = self._st_ring_wp.numpy().copy()  # (substeps, 4, 4)
        sample_indices = np.linspace(
            self.tactile_sample_stride - 1,
            self.substeps - 1,
            self.tactile_samples_per_tick,
            dtype=np.int32,
        )
        ww_250 = ww_all[sample_indices]
        st_250 = st_all[sample_indices]
        for k in range(self.tactile_samples_per_tick):
            self._tactile_recorder.record_substep(ww_250[k, :, :3], ww_250[k, :, 3:], st_250[k, :, 0])

        if evaluate_task:
            self._step_index += 1
            self._sim_time_s += self.dt_control

        # Read final tick tensors & body poses (1 single sync per 40 ms tick!)
        full_rgb = tens["tactile_rgb"][0].detach().cpu().numpy()
        full_depth = tens["tactile_depth"][0].detach().cpu().numpy()
        full_flow = tens["tactile_flow"][0].detach().cpu().numpy()
        full_press = tens["pressure_pa"][0].detach().cpu().numpy()

        body_q_np = self.state_0.body_q.numpy()
        body_qd_np = self.state_0.body_qd.numpy()
        jq = self.state_0.joint_q.numpy()
        jqd = self.state_0.joint_qd.numpy()

        # Compute exact world poses (position + rotation) for each of the 4 GelSight Mini pads
        pad_pos_w = np.zeros((4, 3), dtype=np.float64)
        pad_rots = np.zeros((4, 3, 3), dtype=np.float64)
        for p_idx, (b_id, p_off) in enumerate(zip(ri.pad_body_ids, ri.pad_local_offsets)):
            pb = body_q_np[b_id, :3].astype(np.float64)
            Rb = quat_xyzw_to_matrix(body_q_np[b_id, 3:7])
            p_loc = np.array([p_off.p[0], p_off.p[1], p_off.p[2]], dtype=np.float64)
            q_off = np.array([p_off.q[0], p_off.q[1], p_off.q[2], p_off.q[3]], dtype=np.float64)
            pad_pos_w[p_idx] = pb + Rb @ p_loc
            pad_rots[p_idx] = Rb @ quat_xyzw_to_matrix(q_off)

        # Distinct TRUE 1 kHz native FR3 joint torques vs estimated 6-axis wrist wrench (with exact pad-to-TCP lever arm!)
        ql_now = jq[ri.left_arm_q_slice]
        qr_now = jq[ri.right_arm_q_slice]
        tcp_l = self.kin["left"].fk_tcp_pose_w(ql_now)[:3].astype(np.float64)
        tcp_r = self.kin["right"].fk_tcp_pose_w(qr_now)[:3].astype(np.float64)
        r_l0 = pad_pos_w[0] - tcp_l
        r_l1 = pad_pos_w[1] - tcp_l
        r_r0 = pad_pos_w[2] - tcp_r
        r_r1 = pad_pos_w[3] - tcp_r

        idx_1k = np.linspace(0, self.substeps - 1, 40, dtype=np.int32)
        ww_1k = ww_all[idx_1k].astype(np.float64)  # (40, 4, 6)
        f_l0, t_l0 = ww_1k[:, 0, :3], ww_1k[:, 0, 3:]
        f_l1, t_l1 = ww_1k[:, 1, :3], ww_1k[:, 1, 3:]
        f_r0, t_r0 = ww_1k[:, 2, :3], ww_1k[:, 2, 3:]
        f_r1, t_r1 = ww_1k[:, 3, :3], ww_1k[:, 3, 3:]
        w_left_40 = np.concatenate([f_l0 + f_l1, t_l0 + t_l1 + np.cross(r_l0, f_l0) + np.cross(r_l1, f_l1)], axis=-1)
        w_right_40 = np.concatenate([f_r0 + f_r1, t_r0 + t_r1 + np.cross(r_r0, f_r0) + np.cross(r_r1, f_r1)], axis=-1)
        rng_obs = self._rng if use_rng else None
        tau_l_1k, wf_l_1k = self.kin["left"].project_wrenches_batch(ql_now, w_left_40, rng=rng_obs)
        tau_r_1k, wf_r_1k = self.kin["right"].project_wrenches_batch(qr_now, w_right_40, rng=rng_obs)

        tactile_bundle = self._tactile_recorder.finalize_tick(
            full_rgb=full_rgb,
            full_depth=full_depth,
            full_flow=full_flow,
            full_pressure_pa=full_press,
            pad_rotations_w=pad_rots,
            rng=rng_obs,
        )

        cams = None
        self.last_overview_rgb = None
        if self.isaac_renderer is not None:
            ql_f = jq[ri.left_arm_q_slice]
            qr_f = jq[ri.right_arm_q_slice]
            fl_pair = (float(jq[ri.left_finger_q_slice][0]), float(jq[ri.left_finger_q_slice][1]))
            fr_pair = (float(jq[ri.right_finger_q_slice][0]), float(jq[ri.right_finger_q_slice][1]))
            cams, self.last_overview_rgb = self.isaac_renderer.render_all(
                q_left=ql_f,
                q_right=qr_f,
                q_fingers_left=fl_pair,
                q_fingers_right=fr_pair,
                body_q_np=body_q_np,
                head_body_id=ri.head_camera_body_id,
            )
        elif self.renderer is not None:
            cams = self.renderer.render_all(
                body_q_wp=self.state_0.body_q,
                body_q_np=body_q_np,
                head_body_id=ri.head_camera_body_id,
                left_hand_body_id=ri.left_hand_body_id,
                right_hand_body_id=ri.right_hand_body_id,
                d405_mount_xyz=self.dims.d405_mount_xyz_m,
                d405_mount_rpy=self.dims.d405_mount_rpy_rad,
            )

        ql = jq[ri.left_arm_q_slice].astype(np.float32)
        qr = jq[ri.right_arm_q_slice].astype(np.float32)
        qdl = jqd[ri.left_arm_q_slice].astype(np.float32)
        qdr = jqd[ri.right_arm_q_slice].astype(np.float32)
        g_l = self.dims.gap_for_finger_q(jq[ri.left_finger_q_slice][0], jq[ri.left_finger_q_slice][1])
        g_r = self.dims.gap_for_finger_q(jq[ri.right_finger_q_slice][0], jq[ri.right_finger_q_slice][1])

        obs = ObservationPacket(
            sim_time_s=self._sim_time_s,
            step_index=self._step_index,
            q_left=ql,
            qd_left=qdl,
            q_right=qr,
            qd_right=qdr,
            gripper_width_left_m=float(g_l),
            gripper_width_right_m=float(g_r),
            ee_pose_left_w=self.kin["left"].fk_tcp_pose_w(ql).astype(np.float32),
            ee_pose_right_w=self.kin["right"].fk_tcp_pose_w(qr).astype(np.float32),
            native_joint_torque_left_1khz=tau_l_1k,
            native_joint_torque_right_1khz=tau_r_1k,
            est_wrist_wrench_left_1khz=wf_l_1k,
            est_wrist_wrench_right_1khz=wf_r_1k,
            tactile=tactile_bundle,
            cameras=cams,
        )
        self._last_obs = obs
        if evaluate_task:
            status = self.task.evaluate(body_q_np, body_qd_np, obs, self._step_index)
        else:
            status = TaskEvalStatus(success=False, done=False, metrics={})
        return obs, status

    def get_visible_state_proxy(self) -> VisibleStateProxy:
        assert self.state_0 is not None
        return self.task.get_visible_state_proxy(self.state_0.body_q.numpy())

    def evaluate_current(self, obs: ObservationPacket) -> TaskEvalStatus:
        """Evaluate task metrics at the current state without mutating simulation time."""
        assert self.state_0 is not None
        return self.task.evaluate(
            self.state_0.body_q.numpy(),
            self.state_0.body_qd.numpy(),
            obs,
            obs.step_index,
        )

    def get_tracked_body_poses(self) -> np.ndarray:
        assert self.state_0 is not None and self.scene_artifacts is not None
        bq = self.state_0.body_q.numpy()
        ids = self.scene_artifacts.tracked_body_ids
        if not ids:
            return np.zeros((0, 7), dtype=np.float64)
        return bq[ids].astype(np.float64)
