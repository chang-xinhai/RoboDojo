"""Apply the released normal law to the two wires while retaining each physical surface's friction."""

from fnmatch import fnmatchcase

import mujoco
import numpy as np
from pxr import PhysxSchema, Sdf, UsdShade

from .rope_contact import RopeContact, normal_coefficients


class WireContact(RopeContact):
    def __init__(self, env, plastic):
        model = self.model = env.model
        joints = [j for j in range(model.njnt) if fnmatchcase(model.joint(j).name, plastic["joints"])]
        if not joints or np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_BALL):
            raise ValueError("Wire normal response requires the declared plastic ball joints")
        self.enabled = np.isin(model.geom_bodyid, model.jnt_bodyid[joints])
        self.nominal = np.zeros((model.ngeom, 2))
        self.materials = {}
        layer = env.stage.GetRootLayer()
        copies = {}
        for path, geom in env.author.shape_ids.items():
            if not self.enabled[geom]:
                continue
            prim = env.stage.GetPrimAtPath(path)
            binding = UsdShade.MaterialBindingAPI(prim)
            original = binding.ComputeBoundMaterial("physics")[0].GetPath()
            key = (geom, original)
            if key not in copies:
                # Priority-conditioned wire/post contacts have dedicated low-friction
                # shapes. Preserve those coefficients and combine modes on each copy.
                dest = original.ReplaceName(f"wireNormal{geom}_{original.name}")
                if not Sdf.CopySpec(layer, original, layer, dest):
                    raise RuntimeError(f"Could not copy the wire material {original}")
                material = UsdShade.Material(env.stage.GetPrimAtPath(dest))
                response = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
                response.CreateCompliantContactAccelerationSpringAttr(True)
                response.CreateDampingCombineModeAttr("min")
                response.CreateRestitutionCombineModeAttr("min")
                stiffness, damping = normal_coefficients(model, geom)
                self.nominal[geom] = stiffness, damping
                self.materials.setdefault(geom, []).append((
                    response.CreateCompliantContactStiffnessAttr(stiffness),
                    response.CreateCompliantContactDampingAttr(damping),
                ))
                copies[key] = material
            binding.Bind(copies[key], materialPurpose="physics")
        self.applied = self.nominal.copy()
        self.modified = np.zeros(model.ngeom, dtype=bool)

    def _assign(self, geom, coefficients):
        for stiffness, damping in self.materials[geom]:
            stiffness.Set(float(coefficients[0]))
            damping.Set(float(coefficients[1]))
        self.applied[geom] = coefficients
