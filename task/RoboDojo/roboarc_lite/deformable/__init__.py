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
        self.preserve_finger_hulls = folder.name.removesuffix("-i01") in {
            "knot-untying-05", "knot-untying-07", "rope-threading-06", "rope-threading-07",
            "orbits-01", "slotted-post-ring-02", "wire-splicing-01",
        }
        self.scene_dir = folder / "instance_assets/mujoco"
        self.manifest = json.loads((self.scene_dir / "scene.json").read_text())
        self.cloths = [CoupledCloth(name, record, self.scene_dir)
                       for name, record in self.manifest["entities"].items() if "cloth" in record]
        self.rope_records = {name: r for name, r in self.manifest["entities"].items() if "rope" in r}
        self.handles_ball_springs = not self.cloths and not self.rope_records
        self.handles_soft_grasp = bool(self.cloths)
        self.rope_surfaces = [RopeSurface(self.scene_dir, name, r) for name, r in self.rope_records.items()]
        self.rods = []
        self.rope_contact = None
        self.wire_contact = None
        self.usd_writeback = {}
        self.springs = None

    def author(self, env):
        import mujoco

        model = env.model
        if self.manifest["profile"].get("plastic") and model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
            env.sim.get_physics_context().set_solver_type("PGS")
        active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.angular_contact_friction = bool((model.geom_condim[active] >= 4).any() or (model.pair_dim >= 4).any())
        if self.folder.name == "fiber-bundling-09-i01":
            from .fiber_contact import apply_fiber_pad_response

            apply_fiber_pad_response(env)
        if self.folder.name in ("fiber-bundling-09-i01", "wire-splicing-01-i01"):
            from .priority_material import apply_source_priority

            self.priority_material = apply_source_priority(env)
        if self.rope_records:
            from .rope_contact import RopeContact

            self.rope_contact = RopeContact(env, self.rope_records)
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
        self.rods = [CapsuleRod(env, name, rec, self.scene_dir) for name, rec in self.rope_records.items()]
        if self.handles_ball_springs:
            self.springs = BallSprings(env, self.manifest["profile"])
        for c in self.cloths:
            c.initialize(env)

    def finalize_contact_shapes(self, env):
        if self.folder.name == "wire-splicing-01-i01":
            from .wire_contact import WireContact

            self.wire_contact = WireContact(env, self.manifest["profile"]["plastic"])
        if self.folder.name == "orbits-01-i01":
            from .object_contact import apply_orbits_object_contact

            self.orbits_normal_response = apply_orbits_object_contact(env)

    def before_solver_restart(self, env):
        if self.rope_contact is not None:
            self.rope_contact.reset()
        if self.wire_contact is not None:
            self.wire_contact.reset()
        for rod in self.rods:
            if rod.guard:
                rod.guard.restore_initial_inertias()

    def before_substep(self, env):
        if self.rope_contact is not None:
            self.rope_contact.update(env.contacts)
        if self.wire_contact is not None:
            self.wire_contact.update(env.contacts)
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
        if self.wire_contact is not None:
            desc["wire_normal_contact"] = {
                "wire_geometries": len(self.wire_contact.materials),
                "material_variants": sum(map(len, self.wire_contact.materials.values())),
                "solver": "PhysX compliant acceleration spring",
                "impedance": "source depth law weighted by measured normal force per material link",
            }
        if getattr(self, "orbits_normal_response", None):
            desc["orbits_object_contact"] = self.orbits_normal_response
        if getattr(self, "priority_material", None):
            desc["source_material_priority"] = self.priority_material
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
            desc["rope_normal_contact"] = {
                "capsules": len(self.rope_contact.materials),
                "solver": "PhysX compliant acceleration spring",
                "impedance": "released depth-dependent coefficients weighted by measured normal force per capsule",
            }
            desc["tetrahedral_rope_surfaces"] = {s.name: len(s.indices) for s in self.rope_surfaces}
            desc["tension_dependent_inertia"] = "released inertia rule using endpoint momentum and isolated hand load cells; cuts between unmeasured supports remain unresolved"
        elif self.springs and self.springs.plastic:
            desc["deformable_physics"] = "PhysX spherical joints with the released elastic spring, plastic yield return and viscous torque"
            desc["spherical_joint_solver"] = env.sim.get_physics_context().get_solver_type()
        else:
            desc["deformable_physics"] = "PhysX spherical joints with the released passive springs, damping and overspeed damping"
        return desc

    def observe(self, env, obs):
        if self.rods:
            obs["rope_tension"] = {r.name: r.guard.report() for r in self.rods if r.guard}
        if self.cloths:
            obs["cloth_coupling"] = {c.name: c.measurements(env) for c in self.cloths}
        return obs


class BlanketAdapter(DeformableAdapter):
    explicit_position_hinges = True
    fingertip_material = None

    def finalize_contact_shapes(self, env):
        super().finalize_contact_shapes(env)
        self.sample_rail_motors = env.instance["simulator"]["task_id"] == "blanket_fold"
        if self.sample_rail_motors:
            from .fingertip_material import OpposedFingertipMaterial

            self.fingertip_material = OpposedFingertipMaterial(env)
            self.fingertip_material.watch()

    def before_solver_restart(self, env):
        super().before_solver_restart(env)
        if self.fingertip_material is not None:
            self.fingertip_material.watch()

    def close(self, env):
        if self.fingertip_material is not None:
            self.fingertip_material.close()

    def author(self, env):
        from ..core.aloha_rails import replace_finger_mimics

        super().author(env)
        replace_finger_mimics(env)
        env.sim.get_physics_context().set_solver_type("PGS")

    def initialize(self, env):
        from ..core.joint_friction import bounded_friction_drives

        super().initialize(env)
        # A repeated reset creates new PhysX articulation views.
        self.dry_friction = bounded_friction_drives(env)
        if self.fingertip_material is not None and self.fingertip_material.pending:
            self.fingertip_material.configure()

    def before_substep(self, env):
        super().before_substep(env)
        for drive in self.dry_friction:
            drive.update()
            if self.sample_rail_motors:
                # The coupled dry-friction solution is submitted with the motor efforts.
                damping = drive.view.get_dof_dampings().copy()
                damping[0, drive.slots] = 0
                drive.view.set_dof_dampings(damping, env._idx)
                drive.rails.sample_position_motors()

    def observe(self, env, obs):
        super().observe(env, obs)
        obs["finger_rail_efforts_n"] = {
            name: value for drive in self.dry_friction for name, value in drive.rails.read_efforts().items()
        }
        return obs

    def describe(self, env, desc):
        super().describe(env, desc)
        if self.fingertip_material is not None:
            desc["opposed_fingertip_material"] = self.fingertip_material.readback
        desc["blanket_finger_rail_equalities"] = [
            {"source_equality": int(eid),
             "joints": [env.model.joint(jid).name for jid in (env.model.eq_obj1id[eid], env.model.eq_obj2id[eid])],
             "solref": env.model.eq_solref[eid].tolist(), "solimp": env.model.eq_solimp[eid].tolist()}
            for eid in sorted(env.author.force_rail_equalities)
        ]
        desc["blanket_robot_drives"] = {
            "solver": env.sim.get_physics_context().get_solver_type(),
            "joints": {name: row for drive in self.dry_friction for name, row in drive.readback().items()},
        }
        return desc


class FiberBundlingAdapter(DeformableAdapter):
    def initialize(self, env):
        from .fiber_touch import FiberPadTouch

        super().initialize(env)
        self.role_contact_sensor = FiberPadTouch(env)

    def before_substep(self, env):
        self.role_contact_sensor.capture()
        super().before_substep(env)

    def describe(self, env, desc):
        desc = super().describe(env, desc)
        desc["fiber_contact_observation"] = self.role_contact_sensor.describe()
        return desc


def make_adapter(instance_dir):
    path = Path(instance_dir)
    base = path.name.removesuffix("-i01")
    if base in BASES and base.startswith("blanket-"):
        return BlanketAdapter(path)
    if base == "fiber-bundling-09":
        return FiberBundlingAdapter(path)
    return DeformableAdapter(path) if base in BASES else None
