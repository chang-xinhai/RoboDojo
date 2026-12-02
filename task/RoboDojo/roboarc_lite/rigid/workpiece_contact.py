"""PhysX acceleration springs for frozen workpieces with verified normal-contact parameters."""

import mujoco
from pxr import PhysxSchema, Sdf, UsdShade


class WorkpieceNormalResponse:
    def finalize_contact_shapes(self, env):
        model, stage = env.model, env.stage
        if not model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT) or model.npair:
            raise ValueError("Workpiece normal response requires diagonal-exact contacts without explicit geom pairs")
        ids = {
            gid for gid in env.author.shape_ids.values()
            if "::" in model.body(int(model.geom_bodyid[gid])).name
        }
        if not ids:
            raise ValueError("No frozen workpiece collision shapes were registered")
        materials = {}
        self.cases = {}
        for path, gid in env.author.shape_ids.items():
            if gid not in ids:
                continue
            low, high = model.geom_solimp[gid, :2]
            tau, ratio = model.geom_solref[gid]
            if not (0 < low < high < 1 and tau >= 2 * model.opt.timestep and ratio > 0):
                raise ValueError(f"Unsupported positive-format contact parameters for workpiece geometry {gid}")
            # Local normal response at the source impedance curve's zero-penetration bound.
            stiffness = low**2 / ((1 - low) * (high * tau * ratio)**2)
            damping = 2 * low / ((1 - low) * high * tau)
            binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path))
            original = binding.ComputeBoundMaterial("physics")[0].GetPath()
            key = (str(original), float(stiffness), float(damping))
            if key not in materials:
                new = original.ReplaceName(original.name + "_partNormal" + str(len(materials)))
                layer = stage.GetRootLayer()
                if not Sdf.CopySpec(layer, original, layer, new):
                    raise RuntimeError(f"Failed to copy the workpiece contact material {original} to {new}")
                material = UsdShade.Material.Get(stage, new)
                api = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
                api.CreateCompliantContactAccelerationSpringAttr(True)
                api.CreateCompliantContactStiffnessAttr(float(stiffness))
                api.CreateCompliantContactDampingAttr(float(damping))
                api.CreateRestitutionCombineModeAttr("min")
                api.CreateDampingCombineModeAttr("min")
                materials[key] = material
                self.cases[str(new)] = dict(
                    stiffness_actual=float(api.GetCompliantContactStiffnessAttr().Get()),
                    damping_actual=float(api.GetCompliantContactDampingAttr().Get()),
                    solimp=model.geom_solimp[gid].tolist(),
                    solref=model.geom_solref[gid].tolist(),
                    source_solmix=float(model.geom_solmix[gid]),
                    source_priority=int(model.geom_priority[gid]),
                    bound="lower",
                )
            binding.Bind(materials[key], materialPurpose="physics")
        self.total = len(ids)

    def describe(self, env, description):
        description.update(workpiece_normal_response=self.cases, workpiece_sources=self.total)
        return description


class CastCoilHard(WorkpieceNormalResponse):
    """Use the measured workpiece material with the released-reference PGS setup."""

    def author(self, env):
        env.sim.get_physics_context().set_solver_type("PGS")
