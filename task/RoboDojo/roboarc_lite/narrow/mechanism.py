"""Task-specific diagnostic readouts of the state passed to the official terminal predicate."""

import json
from pathlib import Path

import numpy as np


# Least squares on the two pad/rod contact manifolds from the released cast-cage
# reference (136 contact samples). Retain this pair for transfer to owl and lock.
PAD_STIFFNESS_N_M = 19044.0
PAD_DAMPING_NS_M = 354.6


class NarrowPassageAdapter:
    def __init__(self, instance_dir):
        folder = Path(instance_dir)
        instance = json.loads((folder / "instance.json").read_text())
        self.variation = instance["resolved_variation_id"]
        specs = {
            "hedgehog_in_cage_cast_cage": (("hedgehog_ball", "push_rod"), ()),
            "hedgehog_in_cage_owl": (("owl", "rod"), (("owl", "wing"),)),
            "lock_picking_medium": (("lock_key",), tuple((f"lock_disc_{i}", "disc_hinge") for i in range(3))),
        }
        if self.variation not in specs:
            raise ValueError(f"Unsupported narrow-passage variation {self.variation}")
        self.bodies, self.joints = specs[self.variation]
        scene = json.loads((folder / "instance_assets/mujoco/scene.json").read_text())
        self.body_names = [link["body"] for entity in self.bodies for link in scene["entities"][entity]["links"]]
        self.origin = {}
        self.state = None

    def author(self, env):
        """Give the four Robotiq 2F-85 pad boxes their measured normal force response."""
        from pxr import PhysxSchema, UsdPhysics, UsdShade

        if self.variation == "hedgehog_in_cage_cast_cage":
            env.sim.get_physics_context().set_solver_type("PGS")
        self.pad_geom_names = []
        for geom_id, path in env.author.shapes.items():
            name = env.model.geom(geom_id).name
            if not name.startswith(("r85_left_pad", "r85_right_pad")):
                continue
            self.pad_geom_names.append(name)
            friction = float(env.model.geom_friction[geom_id, 0])
            mat = UsdShade.Material.Define(env.stage, f"/World/NarrowPassagePads/{name}")
            surface = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            surface.CreateStaticFrictionAttr(friction)
            surface.CreateDynamicFrictionAttr(friction)
            surface.CreateRestitutionAttr(0.0)
            response = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            response.CreateFrictionCombineModeAttr("max")
            response.CreateCompliantContactStiffnessAttr(PAD_STIFFNESS_N_M)
            response.CreateCompliantContactDampingAttr(PAD_DAMPING_NS_M)
            response.CreateCompliantContactAccelerationSpringAttr(False)
            UsdShade.MaterialBindingAPI.Apply(env.stage.GetPrimAtPath(path)).Bind(mat, materialPurpose="physics")
        if len(self.pad_geom_names) != 4:
            raise ValueError(f"Expected four Robotiq finger-pad boxes, found {self.pad_geom_names}")

        from .materials import apply_robotiq_priority
        from .hulls import preserve_task_hulls

        self.priority_materials = apply_robotiq_priority(env)
        self.collision_hulls = preserve_task_hulls(env)

    def finalize_contact_shapes(self, env):
        if self.variation == "hedgehog_in_cage_cast_cage":
            from .hulls import use_cast_cage_surfaces

            self.static_cage_meshes = use_cast_cage_surfaces(env)

    def augment_state(self, env, state):
        # This is the same PhysX-derived state the engine will give to TaskDefinition.update.
        self.state = state
        return state

    def describe(self, env, description):
        description["narrow_mechanism"] = {
            "body_names": self.bodies,
            "conditioned_collision_meshes": self.collision_hulls,
            "priority_materials": self.priority_materials,
            "frozen_link_names": self.body_names,
            "finger_pad_normal_contact": {
                "geometry": sorted(self.pad_geom_names),
                "stiffness_N_per_m": PAD_STIFFNESS_N_M,
                "damping_Ns_per_m": PAD_DAMPING_NS_M,
                "source": "two pad/push_rod contacts in hedgehog-in-cage-06-i01",
            },
            "joint_names": self.joints,
            "variation": self.variation,
            "frame": "world (Z up), metre, radian, quaternion wxyz",
        }
        if self.variation == "hedgehog_in_cage_cast_cage":
            description["narrow_mechanism"]["static_cage_meshes"] = self.static_cage_meshes
            description["narrow_mechanism"]["solver"] = env.sim.get_physics_context().get_solver_type()
        return description

    def observe(self, env, obs):
        state = self.state
        if state is None:
            return obs
        bodies = {}
        for name in self.bodies:
            value = state["bodies"][name]
            pos = np.asarray(value["position_m"], dtype=float)
            if name not in self.origin:
                self.origin[name] = pos.copy()
            bodies[name] = {
                "pose_wxyz": [*pos.tolist(), *np.asarray(value["quaternion_wxyz"]).tolist()],
                "translation_from_first_observation_m": (pos - self.origin[name]).tolist(),
                "linear_speed_m_s": float(np.linalg.norm(value["linear_velocity_m_s"])),
                "angular_speed_rad_s": float(np.linalg.norm(value["angular_velocity_rad_s"])),
            }
        hinges = {}
        for entity, name in self.joints:
            joint = state["articulations"][entity]["joints"][name]
            hinges[f"{entity}/{name}"] = float(np.asarray(joint["position"]).item())
        links = {}
        if self.variation == "hedgehog_in_cage_owl":
            for name in ("body", "wings"):
                link = state["articulations"]["owl"]["links"][name]
                links[name] = np.r_[link["position_m"], link["quaternion_wxyz"]].tolist()
        contacts = state["contacts"]
        hand = (state.get("grasp") or {}).get("hands", {}).get("arm", {})
        binding = hand.get("binding") or {}
        obs["narrow_mechanism"] = {
            "assist_phase": hand.get("phase"),
            "assist_target": binding.get("target"),
            "assist_rejection": hand.get("rejection"),
            "bodies": bodies,
            "hinges_rad": hinges,
            "owl_links_pose_wxyz": links,
            "contact_count": len(contacts["link_a"]),
            "assist_active": bool(state["assist_active"]),
        }
        return obs

    def initialize(self, env):
        self.origin.clear()
        self.state = None
