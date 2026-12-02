"""Use actual Isaac Sim PhysX dynamics with the benchmark IKEA operation rules."""
import copy
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .source import ReleaseScene


class IkeaTask:
    def __init__(self, name, scenes, roboarc, app, engine_factory=None, textured_floor=True):
        self._initialize(ReleaseScene(name, scenes, roboarc), app, engine_factory, textured_floor)

    @classmethod
    def from_release(cls, release, app, *, textured_floor=True):
        """Build the PhysX scene from an already verified, unused release instance."""
        task = cls.__new__(cls)
        task._initialize(release, app, None, textured_floor)
        return task

    def _initialize(self, release, app, engine_factory, textured_floor):
        from ..core.contact_window import SourceContactWindow
        from .camera import camera_description
        from .measurements import MeasuredData, MeasurementFunctions

        self.release = release
        self.model = release.model
        self.cameras = camera_description(release)
        self._separate_support_probe = engine_factory is None and release.name == "ikea365"
        if engine_factory is None:
            from ..core.physics import MJCFPhysX
            engine_factory = MJCFPhysX
        from .grippers import IkeaAdapter
        self.adapter=IkeaAdapter(release.name, camera=self.cameras["assembly"] if textured_floor else None)
        self.engine = engine_factory(release.directory / "scene.xml", app, model=self.model,
                                     physics_dt=float(self.model.opt.timestep), substeps=1, adapter=self.adapter)
        self.stage = self.engine.stage
        self.data = MeasuredData(self.engine.data, self.model)
        self.contact_window = SourceContactWindow(self.model)
        self.source_api = release.verifier
        for module in release.modules:
            if hasattr(module, "mujoco"):
                module.mujoco = MeasurementFunctions()
        self._mech_class = type(release.source.mech)
        self._monitor_class = type(release.source.monitor)
        self.task = release.task
        self.control_dt = self.source_api.SUBSTEPS * self.model.opt.timestep
        self.referenced_grader = release.seed
        self._home_model = {name:getattr(self.model,name).copy() for name in
                            ("eq_data","geom_contype","geom_conaffinity","body_contype","body_conaffinity")}
        self._filters = np.array((self.model.geom_contype, self.model.geom_conaffinity))
        self._usd_publication = None
        self._home_dirty = False
        self.reset()

    def _reset_home_physics(self):
        for key, value in self._home_model.items():
            getattr(self.model,key)[:] = value
        home = self.release.home
        reset = self.engine.reset
        if self._home_dirty:
            self._sync_filters()
            reset = getattr(self.engine, "cold_reset", reset)
        reset(qpos=home["qpos"], qvel=home["qvel"], ctrl=home["ctrl"], time=0.)
        self.data.raw = self.engine.data
        self.data.raw.xfrc_applied[:] = home["xfrc_applied"]
        self._restore_warnings(home["warnings"])

    def _restore_warnings(self, warnings):
        for warning, (number, info) in zip(self.data.raw.warning, warnings, strict=True):
            warning.number, warning.lastinfo = number, info

    def reset(self):
        self._reset_home_physics()
        home = self.release.home
        self.data.sample_body_fields()
        self.data.raw.eq_active[:] = home["eq_active"]
        self._measure()
        self.mech = self._mech_class(self.model, self.data, self.task)
        self.monitor = self._monitor_class(self.model, self.data, self.task, self)
        if self._separate_support_probe:
            self.monitor.support_probe = self._support_probe
        self.validity = self.source_api.Validity(self.model, self.data)
        self._active = self.data.eq_active.copy()
        self._sync_filters()
        self.referenced_grader.data = self.data
        self.rows = 0
        self.submitted_rows = 0
        self.physics_steps = 0
        self.weld_events = []
        self.support_runs = []
        self.referenced_grader.slewed_ticks = 0
        self.last_target = home["ctrl"].copy()
        self._home_dirty = False
        # reset() also exposes a USD stage. Publish the measured home pose
        # before returning it to a viewer or a camera, at the same physics time.
        if hasattr(self.engine, "sync_render"):
            self.sync_render()
        return self.observe()

    def close(self):
        self.engine.close()

    def _support_probe(self, seconds=2.0):
        from .measurements import MeasurementFunctions
        from .support_probe import evaluate

        result, receipt = evaluate(self, seconds)
        self.support_runs.append(receipt)
        # The source publishes current-pose derived measurements on return.
        MeasurementFunctions.mj_forward(self.model, self.data)
        return result

    def _measure(self):
        from .measurements import Contacts

        self.data.contacts = Contacts.from_physx(self.contact_window, self.engine.contacts)

    def _sync_constraints(self):
        active = self.data.eq_active
        changed = np.flatnonzero(active != self._active)
        if changed.size and self._usd_publication is not None:
            # Editing a live joint can rebuild its actors from their USD transforms.
            self.sync_render()
        for index in changed:
            # The release writes both local anchors and relative orientation
            # before enabling a weld. A clamped board can share a bolt's anchor.
            self.engine.set_weld(int(index), bool(active[index]), preserve_pose=False)
            self.weld_events.append({"physics_step":self.physics_steps, "equality":int(index), "enabled":bool(active[index])})
        self._active[:] = active
        self._sync_filters()

    def _sync_filters(self):
        # KYRRE can switch dynamic collision groups after an elapsed-time gate
        # even on a substep with no new constraint.
        if (not np.array_equal(self._filters[0], self.model.geom_contype) or
                not np.array_equal(self._filters[1], self.model.geom_conaffinity)):
            self.engine.refresh_collision_filters()
            self._filters[:] = [self.model.geom_contype,self.model.geom_conaffinity]

    def _advance(self, target, count):
        self._home_dirty = True
        self.data.raw.ctrl[:] = target
        for _ in range(count):
            if self.adapter.sampled(self.physics_steps + 1):
                self.data.sample_body_fields()
            for bid in np.flatnonzero(np.any(self.data.raw.xfrc_applied, axis=1)):
                force = self.data.raw.xfrc_applied[bid]
                self.engine.apply_force(int(bid), force[:3], force[3:])
            self.engine.step(target, substeps=1)
            self.physics_steps += 1
            if self.adapter.sampled(self.physics_steps):
                self._measure()
            self.mech.update()
            self.monitor.update()
            self._sync_constraints()

    def step(self, action=None, *, settle_hold=False):
        # The original IKEA365 support-test procedure calls scene.step() once
        # per physics tick while applying its 2 N probe load.
        if action is None:
            self.adapter.probe=True
            try:
                self._advance(self.data.ctrl.copy(), 1)
            finally:
                self.adapter.probe=False
            return None
        requested = np.asarray(action, dtype=float).reshape(-1)
        if requested.shape != (self.model.nu,) or not np.isfinite(requested).all():
            raise ValueError(f"Expected {self.model.nu} finite actuator targets")
        self.last_target = self.referenced_grader.applied(requested)
        self._advance(self.last_target, self.source_api.SUBSTEPS)
        self.rows += 1
        if not settle_hold:
            self.submitted_rows += 1
        self.validity.tick()
        return self.observe()

    def get_state(self):
        return dict(raw={k:getattr(self.data.raw,k).copy() for k in ("qpos","qvel","ctrl","eq_active","xfrc_applied")},
                    warnings=[(int(w.number), int(w.lastinfo)) for w in self.data.raw.warning],
                    sampled_body_fields={k:getattr(self.data,k).copy() for k in self.data._body_fields},
                    solver_contacts=copy.deepcopy(self.engine.contacts),
                    mech=copy.deepcopy(self.mech.state()), monitor=copy.deepcopy(self.monitor.state()),
                    validity=copy.deepcopy(self.validity.state()), events=copy.deepcopy(self.weld_events), time=float(self.data.time),
                    physics_steps=self.physics_steps, contacts=copy.deepcopy(self.data.contacts), rows=self.rows,
                    submitted_rows=self.submitted_rows,
                    last_target=self.last_target.copy(), slew=self.referenced_grader.slewed_ticks)

    def set_state(self, state):
        # Source mechanism histories and contact arrays remain mutable during replay.
        # Keep caller-owned checkpoints reusable across successive restores.
        state = copy.deepcopy(state)
        # Clearing the previous manifold at a common pose also resets the
        # ordering of reactivated welds. Restoring while still in loaded
        # contact can otherwise change the next contact or weld event.
        if self._home_dirty:
            self._reset_home_physics()
        self._home_dirty = True
        raw = state["raw"]
        self.engine.reset(qpos=raw["qpos"], qvel=raw["qvel"], ctrl=raw["ctrl"], time=state["time"])
        self.data.raw = self.engine.data
        self.data.sample_body_fields()
        self.data.raw.xfrc_applied[:] = raw["xfrc_applied"]
        self._restore_warnings(state.get("warnings", self.release.home["warnings"]))
        self.data.raw.eq_active[:] = raw["eq_active"]
        self.mech.set_state(state["mech"])
        self.monitor.set_state(state["monitor"])
        if hasattr(self.engine, "sync_render"):
            # Viewers and any reactivated welds both consume the restored USD poses.
            self.sync_render()
        for idx, active in enumerate(raw["eq_active"]):
            if int(self.model.eq_type[idx]) == 1:
                self.engine.set_weld(idx, bool(active), preserve_pose=False)
        self._sync_filters()
        self._active[:] = self.data.eq_active
        self.validity.set_state(state["validity"])
        self.weld_events = state["events"]
        self.rows = state["rows"]
        self.submitted_rows = state.get("submitted_rows", self.rows)
        self.physics_steps = state["physics_steps"]
        # The engine receives exactly one step per physics tick, including
        # single-tick support probes. Keep the adapter's sampling phase on restore.
        self.engine.substep = self.physics_steps
        self.engine.tick = self.physics_steps
        self.last_target = state["last_target"]
        self.referenced_grader.slewed_ticks = state["slew"]
        self.data.contacts = state["contacts"]
        # Release measurements use the poses from the start of the most recent
        # substep. Angular contact friction uses the preceding solved contacts.
        for key, value in state.get("sampled_body_fields", {}).items():
            getattr(self.data.kinematics, key)[:] = value
        self.engine.contacts = state.get("solver_contacts", [])

    def status(self):
        goal = self.monitor.report()
        terminal = self.validity.terminal()
        success = bool(goal["success"] and terminal["released"] and terminal["at_rest"] and terminal["breakdown"] is None)
        return dict(goal=bool(goal["success"]), success=success, terminal=terminal, report=goal,
                    sim_time_s=float(self.data.time), rows=self.submitted_rows,
                    total_control_ticks=self.rows, physics_steps=self.physics_steps)

    @contextmanager
    def sampled_usd(self, enabled):
        """Temporarily publish physical transforms to USD only when a camera samples them."""
        if not enabled or self._usd_publication is not None:
            yield
            return
        import carb
        settings = carb.settings.get_settings()
        fields = ("/physics/updateToUsd", "/physics/updateVelocitiesToUsd")
        previous = {key: settings.get_as_bool(key) for key in fields}
        self._usd_publication = (settings, previous)
        try:
            for key in fields:
                settings.set_bool(key, False)
            yield
        finally:
            self._usd_publication = None
            for key, value in previous.items():
                settings.set_bool(key, value)

    def sync_render(self):
        if self._usd_publication is None:
            self.engine.sync_render()
            return
        settings, previous = self._usd_publication
        try:
            for key, value in previous.items():
                settings.set_bool(key, value)
            self.engine.sync_render()
        finally:
            for key in previous:
                settings.set_bool(key, False)

    def describe(self):
        return dict(task=self.release.name, actuators=list(self.release.acts), cameras=self.cameras,
                    rtx_tone_mapping=1,
                    control_dt_s=self.control_dt, simulation="Isaac Sim PhysX", seed=0)

    def observe(self):
        return dict(step=self.rows, physics_step=self.physics_steps, sim_time=float(self.data.time),
                    joint_positions=self.data.qpos.copy(), joint_velocities=self.data.qvel.copy(),
                    qpos=self.data.qpos.copy(), qvel=self.data.qvel.copy(), target=self.last_target.copy(),
                    active_equalities=self.data.eq_active.copy(), breakdown=self.validity.breakdown)
