"""Use actual Isaac Sim PhysX dynamics with the benchmark IKEA operation rules."""
import copy
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .camera import camera_description
from .measurements import Contacts, MeasuredData, MeasurementFunctions
from .source import ReleaseScene


class IkeaTask:
    def __init__(self, name, scenes, roboarc, app, engine_factory=None, textured_floor=True):
        release = ReleaseScene(name, scenes, roboarc)
        self.release = release
        self.model = release.model
        self.cameras = camera_description(release)
        if engine_factory is None:
            from ..core.physics import MJCFPhysX
            engine_factory = MJCFPhysX
        from .grippers import IkeaAdapter
        self.adapter=IkeaAdapter(release.name, camera=self.cameras["assembly"] if textured_floor else None)
        self.engine = engine_factory(release.directory / "scene.xml", app, model=self.model,
                                     physics_dt=float(self.model.opt.timestep), substeps=1, adapter=self.adapter)
        self.stage = self.engine.stage
        self.data = MeasuredData(self.engine.data)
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
        self.reset()

    def reset(self):
        for key, value in self._home_model.items():
            getattr(self.model,key)[:] = value
        home = self.release.home
        self.engine.reset(qpos=home["qpos"], qvel=home["qvel"], ctrl=home["ctrl"], time=0.)
        self.data.raw = self.engine.data
        self.data.raw.eq_active[:] = home["eq_active"]
        self._measure()
        self.mech = self._mech_class(self.model, self.data, self.task)
        self.monitor = self._monitor_class(self.model, self.data, self.task, self)
        self.validity = self.source_api.Validity(self.model, self.data)
        self._active = self.data.eq_active.copy()
        self._sync_filters()
        self.referenced_grader.data = self.data
        self.rows = 0
        self.physics_steps = 0
        self.weld_events = []
        self.referenced_grader.slewed_ticks = 0
        self.last_target = home["ctrl"].copy()

    def _measure(self):
        contacts = self.engine.contacts
        # Isaac reports its impulse and normal on A. The source uses force on B.
        self.data.contacts = Contacts(
            [(c["geom_a"], c["geom_b"]) for c in contacts], [c["position_m"] for c in contacts],
            [-np.asarray(c["normal"]) for c in contacts], [c["separation_m"] for c in contacts],
            [-np.asarray(c["force_n"]) for c in contacts])

    def _sync_constraints(self):
        active = self.data.eq_active
        for index in np.flatnonzero(active != self._active):
            self.engine.set_weld(int(index), bool(active[index]), preserve_pose=True)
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
        self.data.raw.ctrl[:] = target
        for _ in range(count):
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

    def step(self, action=None):
        # The original IKEA365 support-test procedure calls scene.step() once
        # per physics tick while applying its 2 N probe load.
        if action is None:
            self.adapter.probe=True
            try:
                self._advance(self.data.ctrl.copy(), 1)
            finally:
                self.adapter.probe=False
            return None
        requested = np.asarray(action, dtype=float)
        if requested.shape != (self.model.nu,) or not np.isfinite(requested).all():
            raise ValueError(f"Expected {self.model.nu} finite actuator targets")
        self.last_target = self.referenced_grader.applied(requested)
        self._advance(self.last_target, self.source_api.SUBSTEPS)
        self.rows += 1
        self.validity.tick()
        return self.observe()

    def get_state(self):
        return dict(raw={k:getattr(self.data.raw,k).copy() for k in ("qpos","qvel","ctrl","eq_active","xfrc_applied")},
                    mech=copy.deepcopy(self.mech.state()), monitor=copy.deepcopy(self.monitor.state()),
                    validity=self.validity.state(), events=copy.deepcopy(self.weld_events), time=float(self.data.time),
                    physics_steps=self.physics_steps, contacts=self.data.contacts, rows=self.rows,
                    last_target=self.last_target.copy(), slew=self.referenced_grader.slewed_ticks)

    def set_state(self, state):
        raw = state["raw"]
        self.engine.reset(qpos=raw["qpos"], qvel=raw["qvel"], ctrl=raw["ctrl"], time=state["time"])
        self.data.raw = self.engine.data
        self.data.raw.xfrc_applied[:] = raw["xfrc_applied"]
        self.data.raw.eq_active[:] = raw["eq_active"]
        self.mech.set_state(state["mech"])
        self.monitor.set_state(state["monitor"])
        for idx, active in enumerate(raw["eq_active"]):
            if int(self.model.eq_type[idx]) == 1:
                self.engine.set_weld(idx, bool(active), preserve_pose=True)
        self._sync_filters()
        self._active[:] = self.data.eq_active
        self.validity.set_state(state["validity"])
        self.weld_events = state["events"]
        self.rows = state["rows"]
        self.physics_steps = state["physics_steps"]
        self.last_target = state["last_target"]
        self.referenced_grader.slewed_ticks = state["slew"]
        self.data.contacts = state["contacts"]

    def status(self):
        goal = self.monitor.report()
        terminal = self.validity.terminal()
        success = bool(goal["success"] and terminal["released"] and terminal["at_rest"] and terminal["breakdown"] is None)
        return dict(goal=bool(goal["success"]), success=success, terminal=terminal, report=goal,
                    sim_time_s=float(self.data.time), rows=self.rows, physics_steps=self.physics_steps)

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
                    control_dt_s=self.control_dt, simulation="Isaac Sim PhysX", seed=0)

    def observe(self):
        return dict(step=self.rows, physics_step=self.physics_steps, sim_time=float(self.data.time),
                    joint_positions=self.data.qpos.copy(), joint_velocities=self.data.qvel.copy(),
                    qpos=self.data.qpos.copy(), qvel=self.data.qvel.copy(), target=self.last_target.copy(),
                    active_equalities=self.data.eq_active.copy(), breakdown=self.validity.breakdown)
