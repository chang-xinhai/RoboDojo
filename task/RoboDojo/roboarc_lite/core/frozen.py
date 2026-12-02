"""Run native PhysX integration against RoboARC's released task declarations and grader."""

import json
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

from .contact_window import SourceContactWindow
from .physics import MJCFPhysX


class FrozenPhysXTask(MJCFPhysX):
    def __init__(self, instance_dir, roboarc_root, app, adapter=None):
        self.instance_dir, self.roboarc_root = Path(instance_dir).resolve(), Path(roboarc_root).resolve()
        sys.path.insert(0, str(self.roboarc_root / "source"))
        from omegaconf import OmegaConf
        from topogym.config.scene import load_scene_config
        from topogym.simulator.config import SimulatorConfig
        from topogym.simulator.env import Env

        self.instance = json.loads((self.instance_dir / "instance.json").read_text())
        cfg = dict(self.instance["simulator"])
        for key in ("mujoco_scene", "mujoco_birth", "mujoco_settled_state", "ipc_settled_state"):
            if cfg.get(key):
                cfg[key] = str(self.instance_dir / cfg[key])
        for key in ("initial_state_path", "fold_target_path"):
            if cfg.get("task_parameters", {}).get(key):
                cfg["task_parameters"][key] = str(self.instance_dir / cfg["task_parameters"][key])
        cfg["asset_root"] = str(self.roboarc_root / "source/assets")
        self.register_compiler_mesh_frames = mujoco.mj_versionString() == "3.14.0"
        self.condition_task_hulls = cfg["task_id"] in {
            "cast_keyhole",
            "interlocked_claws",
            "horseshoe_ring",
            "bed_bolt",
            "clock_assembling",
        }
        self.aloha_robot = cfg["robot_id"] == "aloha"
        self.aloha_pad_response = self.aloha_robot and (self.condition_task_hulls or cfg["task_id"] == "cast_coil")
        self._camera_spec = OmegaConf.to_container(load_scene_config(SimulatorConfig(**cfg)).env.cameras, resolve=True)
        self._settle = int(cfg.get("reset_physics_steps", 0))
        if cfg["task_id"] == "wire_splicing" and self.instance.get("state_sha") == "3f36d852dfc7bc65":
            # The released instance generates its public birth by settling 600 ticks.
            # This zero-action archive includes the plastic joints' loaded spring orientations.
            birth = Path(__file__).resolve().parents[1] / "deformable" / "wire_splicing_01_birth.npz"
            cfg["mujoco_settled_state"] = str(birth)
            self._settle = 0
        cfg.update(enable_rgb=False, enable_depth=False, reset_physics_steps=0)
        sys.path.insert(0, str(self.roboarc_root / "scripts/roboarc/shared"))
        import rcb_topogym as protocol

        protocol._install_frozen_assets(self.instance_dir, self.instance.get("asset_identity", {}))
        self.source = Env(SimulatorConfig(**cfg))
        self.source.defer_rgb = True
        self.source.reset()
        self.source_world, self.grader, self.robot = self.source._world, self.source._task, self.source._robot
        self.source_robot = self.robot
        self._dec = int(cfg["control_decimation"])
        self._tick_dt = float(cfg["physics_dt_s"])
        if adapter is None:
            from ..deformable import make_adapter

            adapter = make_adapter(self.instance_dir)
            if adapter is None and (cfg["task_id"], cfg["variation_id"]) == ("horseshoe_ring", "horseshoe_ring_very_easy"):
                class ProjectedGaussSeidel:
                    def author(self, env):
                        env.sim.get_physics_context().set_solver_type("PGS")

                adapter = ProjectedGaussSeidel()
            if adapter is None and (cfg["task_id"], cfg["variation_id"]) == ("cast_coil", "cast_coil_hard"):
                from ..rigid.workpiece_contact import CastCoilHard

                adapter = CastCoilHard()
            if adapter is None and (cfg["task_id"], cfg["variation_id"]) == ("interlocked_claws", "interlocked_claws_rd_easy"):
                from ..rigid.clock_arm_response import ClockArm

                adapter = ClockArm()
            if adapter is None and (cfg["task_id"], cfg["variation_id"]) in {
                ("interlocked_claws", "interlocked_claws_rd_hard"),
                ("cast_coil", "cast_coil_v2_very_easy"),
            }:
                from ..rigid.workpiece_contact import WorkpieceNormalResponse

                adapter = WorkpieceNormalResponse()
            if adapter is None and (cfg["task_id"], cfg["variation_id"]) == ("bed_bolt", "bed_bolt_square"):
                from ..rigid.bed_square import BedSquare

                adapter = BedSquare()
            if adapter is None and cfg["task_id"] == "clock_assembling":
                from ..rigid.clock_winding import WindingArm

                adapter = WindingArm()
        w = self.source_world
        self.contact_window = SourceContactWindow(w.model)
        self.operator = protocol.Session.__new__(protocol.Session)
        op = self.operator
        op.env = self.source
        op.task = cfg["task_id"]
        op.config = cfg
        op.n_steps = 0
        op.instability = None
        op.control_hz = self.instance["control_hz"]
        op.robot = protocol._Robot(
            self.robot, self.source.timing_spec, gripper_space=self.instance.get("gripper_space", "native")
        )
        op.knot_predicate_vectorized = protocol._speed_up_knot_predicate(cfg["task_id"])
        op.settle_only_when_reached = protocol._settle_only_when_reached(self.grader)
        op.particle_speed_guard = protocol._guard_particle_speeds(self.grader, op._on_instability)
        op.rules = protocol._install_rules(op)
        super().__init__(cfg["mujoco_scene"], app, model=w.model, data=w.data, substeps=w.substeps, adapter=adapter)
        self.mechanism = None
        if w._mechanism:
            from ..rigid.mechanisms import Mechanism

            self.mechanism = Mechanism(self, w._mechanism)
        self._home_targets = self.robot.capture_state()
        self._world_birth = None
        self._last_substep_effort = None
        self.control_step = 0
        self._ready = False
        self._deferred_usd_settings = None
        if os.environ.get("ROBOARC_DEFER_RIGID_USD") == "1" and self.aloha_pad_response:
            import carb

            self._deferred_usd_settings = carb.settings.get_settings()
        w._read_contacts = self._measured_contacts

    def _measured_contacts(self):
        c = [event for event, excluded in self.contact_window.rows(self.contacts) if not excluded]

        def values(key, dtype, cols=0):
            arr = np.array([r[key] for r in c], dtype=dtype)
            return arr.reshape(-1, cols) if cols else arr

        contacts = {k: values(k, np.int64) for k in ("link_a", "link_b", "geom_a", "geom_b")}
        contacts.update(
            force=-values("force_n", float, 3),
            position=values("position_m", float, 3),
            penetration=-values("separation_m", float),
        )
        effort = self.data.qfrc_actuator if self._last_substep_effort is None else self._last_substep_effort
        return dict(contacts=contacts, qfrc_actuator=effort.copy())

    def reset(self):
        self._last_substep_effort = None
        w = self.source_world
        if self._world_birth is not None:
            # Grasp anchors, slip/work windows, plastic rest shapes and mechanism
            # switches are episode state, even when qpos and qvel already match.
            w.restore_state(self._world_birth)
            self._base_reset(*self._initial[:3])
            if self.mechanism:
                self.mechanism.reset()
                self.mechanism.force_views.clear()
            self._hook("before_solver_restart")
            # PhysX creates contacts from the stage transforms when it restarts.
            # Publish the birth poses before recreating the scene, then initialize
            # the fresh tensors with the source velocities and control targets.
            self._publish_rigid_transforms()
            self._restart_solver(self.angular_friction is not None)
        self._base_reset(*self._initial[:3])
        self.robot.apply_action(self._home_targets.targets)
        if w._mechanism:
            self.mechanism.reset()
        w.physics_step = 0
        self.control_step = 0
        self._hook("initialize")
        if self._world_birth is None:
            # Some adapters create the source grasp manager during initialization.
            self._world_birth = w.capture_state()
        # Internal settling precedes the public time origin.
        for _ in range(self._settle * self.substeps):
            self._advance(report_contact_wrenches=False)
        self.data.time = 0.0
        self.substep = 0
        self.data.ncon = 0
        self.public_action = np.array(self.instance["reset_joint_targets"])
        self.operator._targets = self.public_action.copy()
        self.operator.n_steps = 0
        self.operator.instability = None
        self.operator.last_forcing = None
        self.operator.last_guard = None
        self.operator.last_static_guard = None
        self.operator.monitor.reset()
        self._live_state()
        if w._contact_collector:
            from .contacts import sample_birth

            sample_birth(self, w._contact_collector)
        self._current_state = self._state()
        self.grader.initialize(self._current_state)
        self._ready = True
        # The returned stage and the first observation describe the same instant,
        # including cloth and rope geometry left over from an earlier episode.
        self.sync_render()
        return self.observe()

    def _live_state(self):
        w = self.source_world
        w._version += 1
        w._velocities = None
        w._readout = self._measured_contacts()

    def _state(self):
        state = self.source_world.read_state()
        self._hook("augment_state", state)
        return state

    def _equalities(self):
        for eid in np.flatnonzero(self._previous_eq != self.data.eq_active):
            if eid in self.author.constraints:
                self.set_weld(int(eid), bool(self.data.eq_active[eid]), preserve_pose=eid in self.author.sensors)
        self._previous_eq[:] = self.data.eq_active

    def _copy_contacts(self):
        from scipy.linalg import norm

        d, m = self.data, self.model
        d.ncon = 0
        for event, excluded in self.contact_window.rows(self.contacts):
            c = mujoco.MjContact()
            c.geom[:] = [event["geom_a"], event["geom_b"]]
            c.geom1, c.geom2 = c.geom
            c.pos[:] = event["position_m"]
            c.dist = event["separation_m"]
            c.exclude = excluded
            n = -np.asarray(event["normal"])
            tangent = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.85 else [0.0, 1.0, 0.0])
            tangent /= max(norm(tangent), 1e-20)
            c.frame[:] = np.r_[n, tangent, np.cross(n, tangent)]
            if mujoco.mj_addContact(m, d, c):
                raise RuntimeError("Measured contact list exceeds MJCF readout capacity")

    def _sample_collector(self, collector, k):
        parts = (None, "gripper", "arm")
        sensor = getattr(self.adapter, "role_contact_sensor", None)
        events = self.contacts if sensor is None else sensor.contacts(self.contacts)
        for e in events:
            a, b = e["geom_a"], e["geom_b"]
            ra, rb = collector.role[[a, b]]
            ta, tb = collector.declared[[ra, rb]]
            if e["separation_m"] <= 0 and self.contact_window.exclude(e) == 0 and (
                (ra == collector.robot_code and tb) or (rb == collector.robot_code and ta) or (ta and tb and ra != rb)
            ):
                collector.summary["events"].append(
                    dict(
                        geom_a=a,
                        geom_b=b,
                        role_a=collector.names[ra],
                        role_b=collector.names[rb],
                        robot_part_a=parts[collector.part[a]],
                        robot_part_b=parts[collector.part[b]],
                        touching=True,
                        substep=k,
                        penetration_m=-e["separation_m"],
                        force_n=None if e["force_n"] is None else float(np.linalg.norm(e["force_n"])),
                    )
                )
        collector.summary["sampled_substeps"] += 1

    def _sample_grasp(self, backend, prev):
        # Newton's translational balance reconstructs the external constraint load on a free target from
        # measured PhysX momentum, gravity and contact impulses; the original time-window test uses its norm.
        for (hand, target), eid in backend.welds.items():
            if eid not in backend._window and eid not in backend._untouched:
                continue
            b = backend.targets[target][1].idx
            if eid in backend._window:
                p = self.body_velocities([b])[0]
                centre = self.data.xipos[b] - self.data.xpos[b]
                com_v = p[:3] + np.cross(p[3:], centre)
                external = np.zeros(3)
                fingers = backend._finger_bodies[hand]
                touch = False
                for ev in self.contacts:
                    a, z = ev["link_a"], ev["link_b"]
                    if a == b or z == b:
                        external += (1 if a == b else -1) * np.asarray(ev["force_n"])
                        if (z if a == b else a) in fingers and self.contact_window.exclude(ev) is not None:
                            touch = True
                force = (
                    self.model.body_mass[b] * ((com_v - prev.get(b, com_v)) / self.sub_dt - self.model.opt.gravity)
                    - external
                )
                # A single rigid binding is isolated on a collision-free hand load cell.
                # Bundle bindings share that sensor; retain each link's momentum balance separately.
                sensor = self._sensor_indices.get(eid)
                unique = sensor is not None and all(
                    self._sensor_indices.get(other) != sensor for other in backend._window if other != eid
                )
                if unique:
                    view, link = self._sensor_indices[eid]
                    wrench = view.get_link_incoming_joint_force()[0, link]
                    force = wrench[:3]
                    if eid in backend._work:
                        hand_id = int(self.model.eq_obj1id[eid])
                        handv = self.body_velocities([hand_id])[0]
                        from scipy.spatial.transform import Rotation

                        R = Rotation.from_quat(np.roll(self.data.xquat[hand_id], -1))
                        lever = self.data.xpos[hand_id] - self.data.xpos[b]
                        targetv = p[:3] + np.cross(p[3:], lever)
                        # The parent acts on its fixed sensor child. The opposite force on the
                        # hand and the transmitted force on the target form this power pair.
                        power = R.apply(wrench[:3]) @ (targetv - handv[:3]) + R.apply(wrench[3:]) @ (p[3:] - handv[3:])
                        backend._work[eid] += float(power) * self.sub_dt
                        if backend._work[eid] > backend.work_limit:
                            backend._slipped.add(eid)
                win = backend._window[eid]
                win.append(float(np.linalg.norm(force)))
                if sum(win) / backend.slip_samples > backend.slip_force:
                    backend._slipped.add(eid)
                if eid in backend._untouched:
                    backend._untouched[eid] = 0.0 if touch else backend._untouched[eid] + self.sub_dt

    def _tick(self):
        w = self.source_world
        manager = w._grasp_manager
        rigid = manager if manager and not getattr(self.adapter, "handles_soft_grasp", False) else None
        if rigid:
            rigid.before_tick(self.tick + 1)
        self._equalities()
        collector = w._contact_collector
        if collector:
            collector.begin(self.tick + 1)
            sensor = getattr(self.adapter, "role_contact_sensor", None)
            collector.summary["source"] = "physx_substep_contacts" if sensor is None else sensor.substep_source
        for k in range(self.substeps):
            prev = {}
            if rigid and getattr(rigid.backend, "_window", None):
                be = rigid.backend
                for (_, target), eid in be.welds.items():
                    if eid in be._window:
                        b = be.targets[target][1].idx
                        p = self.body_velocities([b])[0]
                        prev[b] = p[:3] + np.cross(p[3:], self.data.xipos[b] - self.data.xpos[b])
            if self.mechanism:
                self.mechanism.before_substep()
            self._advance(
                read=k == self.substeps - 1 or bool(prev) or self.adapter is not None or self.mechanism is not None,
                sample_drive_effort=k == self.substeps - 1,
            )
            if collector:
                self._sample_collector(collector, k)
            if prev:
                self._sample_grasp(rigid.backend, prev)
        if collector:
            collector.end()
        self._live_state()
        if self.contacts and (
            w._mechanism
            or (rigid and (getattr(rigid.backend, "_closure", None) or getattr(rigid.backend, "_weak", None)))
        ):
            self._copy_contacts()
        else:
            self.data.ncon = 0
        if w._mechanism:
            self.mechanism.tick()
            self._equalities()
        self.tick += 1
        w.physics_step = self.tick
        if rigid:
            rigid.after_tick(self._tick_dt)
            self._equalities()
        return self._state()

    def step(self, action):
        settings = self._deferred_usd_settings
        if settings is None:
            return self._step_controls(action)
        # Publish stage transforms once per public action. The original sensors,
        # contacts, grader and controls continue to consume every physics tick.
        keys = ("/physics/updateToUsd", "/physics/updateVelocitiesToUsd")
        previous = {key: settings.get_as_bool(key) for key in keys}
        try:
            for key in keys:
                settings.set_bool(key, False)
            return self._step_controls(action)
        finally:
            for key, enabled in previous.items():
                settings.set_bool(key, enabled)
            if previous[keys[0]]:
                self.sync_render()

    def _step_controls(self, action):
        q = np.asarray(action, np.float32).reshape(-1)
        if q.size != self.operator.robot.action_dim or not np.isfinite(q).all():
            raise ValueError(f"Expected {self.operator.robot.action_dim} finite action entries")
        if not self._ready:
            self.reset()
        if self.grader.result.terminated:
            return self.observe()
        self.public_action = q.copy()
        op = self.operator
        q = op.robot.clip(q.astype(float))
        q, _ = op._slew(q)
        q = op.table_guard.apply(q, op._targets)
        if any(e["separation_m"] < -0.005 for e in self.contacts):
            self._copy_contacts()
            q = op.static_guard.apply(q)
        else:
            op.last_static_guard = None
        self.robot.apply_action(op.robot.command(q))
        self.set_action(self.data.ctrl.copy())
        self.control_step += 1
        for i in range(self._dec):
            self._current_state = self._tick()
            self.grader.complete_metrics = i == self._dec - 1
            try:
                r = self.grader.update(self._current_state, self._tick_dt)
            finally:
                self.grader.complete_metrics = True
            if r.terminated:
                break
        # The released monitor labels events with n_steps + 1 during the tick.
        op._targets = q.copy()
        op.n_steps += 1
        return self.observe()

    def observe(self):
        r = self.grader.result
        state = self._current_state
        position = self.operator.robot.positions()
        velocity = self.operator.robot.velocities()
        review = self.operator.monitor.review()
        pending = bool(r.task_success and review)
        status = (
            "success_pending_review"
            if pending
            else ("success" if r.task_success else ("failure" if r.terminated else "running"))
        )
        if r.terminated and r.reason == "simulator_instability":
            status = "simulator_instability"
        out = dict(
            step=self.control_step,
            physics_step=self.tick,
            sim_time=float(self.data.time),
            status=status,
            grade=float(r.reward) if not pending else 0.0,
            failure=r.reason if r.terminated and not r.task_success else None,
            action=self.public_action.copy(),
            joint_positions=position,
            joint_velocities=velocity,
            joint_efforts=self.operator.robot.efforts(),
            grasp_active=bool(state.get("assist_active")),
            active_grasp_welds=[
                self.model.eq(int(eid)).name
                for eid in np.flatnonzero(self.data.eq_active)
                if eid in self.author.sensors
            ],
            body_twists_world={
                name: np.r_[b["linear_velocity_m_s"], b["angular_velocity_rad_s"]]
                for name, b in state["bodies"].items()
                if name not in ("robot", "table", "ground", "goal_region")
            },
            metrics=dict(r.metrics),
            body_poses_wxyz={
                name: np.r_[b["position_m"], b["quaternion_wxyz"]]
                for name, b in state["bodies"].items()
                if name != "robot"
            },
        )
        out["metrics"]["physical_goal_met"] = bool(r.task_success)
        out["metrics"]["contact_review"] = review
        out["metrics"]["forcing"] = self.operator.monitor.forcing()
        if self.operator.instability:
            out["metrics"]["instability"] = dict(self.operator.instability)
        self._hook("observe", out)
        return out

    def describe(self):
        cams = {}
        for name, spec in self._camera_spec.items():
            a = spec.get("attach", {})
            fixed = not a.get("enabled")
            parent = None if fixed else self.body_paths[a["link"]]
            pos, target, up = (
                (spec["pos"], spec["lookat"], spec["up"])
                if fixed
                else (a["offset_pos"], a["offset_lookat"], a["offset_up"])
            )
            cams[name] = dict(
                parent_path=parent,
                position=pos,
                target=target,
                up=up,
                resolution=spec["res"],
                fov_y_deg=spec["fov"],
                near=spec["near"],
                far=spec["far"],
            )
        out = dict(
            task=self.instance_dir.name,
            backend="Isaac Sim PhysX",
            action_layout=self.instance["action_layout"],
            physics_dt=self._tick_dt,
            solver_substeps=self.substeps,
            control_decimation=self._dec,
            cameras=cams,
            rigid_bodies=len(self.author.rigid),
            collision_shapes=len(self.author.shapes),
            grader=type(self.grader).__name__,
        )
        from pxr import PhysxSchema, UsdPhysics

        out["enabled_physx_colliders_at_reset"] = sum(
            bool(UsdPhysics.CollisionAPI(self.stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get())
            for path in self.author.shape_ids
        )
        scene = next(prim for prim in self.stage.Traverse() if prim.IsA(UsdPhysics.Scene))
        physics = PhysxSchema.PhysxSceneAPI(scene)
        out["solver"] = {
            "type": str(physics.GetSolverTypeAttr().Get()),
            "external_forces_every_iteration": bool(physics.GetEnableExternalForcesEveryIterationAttr().Get()),
            "conditioned_task_hulls": len(self.author.conditioned_hulls),
            "source_sleep_enabled": self.author.source_sleep_enabled,
            "forcing_effort_source": "released actuator force law and limits at measured PhysX q, qvel and applied ctrl",
            "forcing_effort_phase": "start of the last solved substep; current state on reset",
            "usd_updates_per_control": 1 if self._deferred_usd_settings is not None else self.substeps * self._dec,
        }
        if self.aloha_pad_response:
            from ..rigid.pads import PAD_DAMPING_S, PAD_NAMES, PAD_STIFFNESS_S2

            out["solver"]["aloha_finger_pads"] = {
                "names": sorted(PAD_NAMES),
                "acceleration_spring": True,
                "stiffness_per_s2": PAD_STIFFNESS_S2,
                "damping_per_s": PAD_DAMPING_S,
            }
        if getattr(self, "opposed_pad_pairs", ()):
            from ..deformable.opposed_pads import DAMPING_NS_M, STIFFNESS_N_M

            out["solver"]["opposed_fingertip_spheres"] = {
                "geom_pairs": self.opposed_pad_pairs,
                "stiffness_n_per_m": STIFFNESS_N_M,
                "damping_ns_per_m": DAMPING_NS_M,
            }
        self._hook("describe", out)
        return out

    def close(self):
        super().close()
        self.source.close()
