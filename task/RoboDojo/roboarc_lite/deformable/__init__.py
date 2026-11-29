"""Adapters for the released Lite cable, cord, wire, and blanket instances."""
import json
from pathlib import Path

from .cloth import CoupledCloth
from .rods import BallSprings, CapsuleRod
from .surface import RopeSurface

BASES = {"knot-untying-05", "knot-untying-07", "orbits-01", "slotted-post-ring-02",
         "fiber-bundling-09", "rope-threading-06", "rope-threading-07", "wire-splicing-01",
         "blanket-flatten-04", "blanket-fold-01", "blanket-fold-04"}


class DeformableAdapter:
    def __init__(self, folder):
        self.folder = folder
        self.scene_dir = folder / "instance_assets/mujoco"
        self.manifest = json.loads((self.scene_dir / "scene.json").read_text())
        self.cloths = [CoupledCloth(name, record, self.scene_dir)
                       for name, record in self.manifest["entities"].items() if "cloth" in record]
        self.rope_records = {name: r for name, r in self.manifest["entities"].items() if "rope" in r}
        self.handles_ball_springs = not self.cloths and not self.rope_records
        self.handles_soft_grasp = bool(self.cloths)
        self.rope_surfaces = [RopeSurface(self.scene_dir, name, r) for name, r in self.rope_records.items()]
        self.rods = []
        self.usd_writeback = {}
        self.springs = None

    def author(self, env):
        if self.folder.name == "fiber-bundling-09-i01":
            from .fiber_contact import apply_fiber_pad_response

            apply_fiber_pad_response(env)
        for surface in self.rope_surfaces:
            surface.author(env)
        for c in self.cloths:
            c.author(env)

    def initialize(self, env):
        if self.rope_records or self.manifest["profile"].get("plastic"):
            import carb
            self.settings = carb.settings.get_settings()
            for k, enabled in self.usd_writeback.items():
                self.settings.set_bool(k, enabled)
            self.usd_writeback = {k: self.settings.get_as_bool(k) for k in
                                  ("/physics/updateToUsd", "/physics/updateVelocitiesToUsd")}
        for rod in self.rods:
            if rod.guard:
                rod.guard.restore_initial_inertias()
        self.rods = [CapsuleRod(env, name, rec, self.scene_dir) for name, rec in self.rope_records.items()]
        if self.handles_ball_springs:
            self.springs = BallSprings(env, self.manifest["profile"])
        for c in self.cloths:
            c.initialize(env)

    def before_substep(self, env):
        if self.usd_writeback and env.substep % env.substeps == 0:
            # Rope and wire links use native PhysX tensors for all dynamics.
            # Publishing every intermediate substep wakes unrelated USD observers.
            for key in self.usd_writeback:
                self.settings.set_bool(key, False)
        for r in self.rods:
            r.step(env)
        if self.springs is not None:
            self.springs.step(env)
        for c in self.cloths:
            c.before(env)

    def after_substep(self, env):
        if self.usd_writeback and env.substep % env.substeps == 0:
            for key, enabled in self.usd_writeback.items():
                self.settings.set_bool(key, enabled)
        for c in self.cloths:
            c.after(env)

    def sync_render(self, env):
        # The original state bridge skins the measured links in source vertex order.
        for surface in self.rope_surfaces:
            surface.update(env._current_state["fem"][surface.name]["position_m"])
        for c in self.cloths:
            c._publish(c.cloth.vertices())

    def describe(self, env, desc):
        if self.folder.name == "fiber-bundling-09-i01":
            from .fiber_contact import describe_fiber_contact

            desc["fiber_contact_response"] = describe_fiber_contact(env)
        if self.folder.name == "wire-splicing-01-i01":
            m = env.model
            joints = {}
            for root, view, _, _, ball in env.arts:
                j = int(m.body_jntadr[root])
                if j < 0 or int(m.jnt_type[j]) != 1 or not ball:
                    continue
                slots = ball[5][ball[3][:, 0] == m.jnt_qposadr[j]].reshape(-1)
                joints[m.body(root).name] = [view.shared_metatype.dof_names[k] for k in slots]
            sensors = env._sensor_indices
            distinct_links = {(id(view), index) for view, index in sensors.values()}
            desc["wire_physical_bindings"] = {
                "world_root_ball_dofs": joints,
                "candidate_bindings": len(env.author.sensors),
                "physx_wrench_channels": len(distinct_links),
                "all_candidate_sensors_bound": set(env.author.sensors) == set(sensors),
            }
            if sorted(map(len, joints.values())) != [3, 3] or len(distinct_links) != 320 or set(env.author.sensors) != set(sensors):
                raise RuntimeError(f"Incomplete wire physical bindings: {desc['wire_physical_bindings']}")
        if self.cloths:
            desc["deformable_physics"] = "PhysX rigid robot and colliders coupled bidirectionally to the released Newton VBD sheet"
        elif self.rods:
            desc["deformable_physics"] = "PhysX capsule chains with released discrete bend, torsion and overspeed damping"
            desc["tetrahedral_rope_surfaces"] = {s.name: len(s.indices) for s in self.rope_surfaces}
            desc["tension_dependent_inertia"] = "released inertia rule using both free ends where possible and the free-side sum outside active supports; cuts between supports are unobservable"
        elif self.springs and self.springs.plastic:
            desc["deformable_physics"] = "PhysX spherical joints with the released elastic spring, plastic yield return and implicit viscous damping"
        else:
            desc["deformable_physics"] = "PhysX spherical joints with the released passive springs, damping and overspeed damping"
        return desc

    def observe(self, env, obs):
        if self.rods:
            obs["rope_tension"] = {r.name: r.guard.report() for r in self.rods if r.guard}
        if self.cloths:
            obs["cloth_coupling"] = {c.name: c.measurements(env) for c in self.cloths}
        return obs


def make_adapter(instance_dir):
    path = Path(instance_dir)
    base = path.name.removesuffix("-i01")
    return DeformableAdapter(path) if base in BASES else None
