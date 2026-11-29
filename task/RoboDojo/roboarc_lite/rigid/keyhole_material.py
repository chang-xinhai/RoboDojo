"""Normal response of the released Cast Keyhole gold and silver collision surfaces."""

import mujoco
import numpy as np
from pxr import PhysxSchema, Sdf, UsdShade


def apply_keyhole_contact(author):
    model, stage = author.m, author.stage
    body_ids = [int(model.body(f"keyhole_{side}::keyhole_{side}").id) for side in ("gold", "silver")]
    parts = np.isin(model.geom_bodyid, body_ids)
    first = np.flatnonzero(parts)[0]
    active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    # In both released instances the fingers have solmix zero. The table,
    # floor and both free parts share the same constant-impedance normal law.
    mixed = active & (model.geom_solmix != 0)
    low, high = model.geom_solimp[first, :2]
    tau, ratio = model.geom_solref[first]
    if not (
        model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
        and not model.npair
        and np.all(model.geom_priority[active] == model.geom_priority[first])
        and np.all(model.geom_solmix[parts] > 0)
        and low == high
        and np.all(model.geom_solimp[mixed] == model.geom_solimp[first])
        and np.all(model.geom_solref[mixed] == model.geom_solref[first])
        and 0 < low < 1
        and tau >= 2 * model.opt.timestep
        and ratio > 0
    ):
        raise ValueError("The released Keyhole part contact law has changed")
    regularizer = (1 - low) / low
    stiffness = low / (regularizer * (high * tau * ratio) ** 2)
    damping = 2 / (regularizer * high * tau)
    layer = stage.GetRootLayer()
    surfaces = {}
    for path, geom in author.shape_ids.items():
        if not parts[geom]:
            continue
        binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path))
        original = binding.ComputeBoundMaterial("physics")[0].GetPath()
        if original not in surfaces:
            copy = original.ReplaceName(original.name + "_keyholeNormal")
            if not Sdf.CopySpec(layer, original, layer, copy):
                raise RuntimeError(f"Could not copy Keyhole surface material {original}")
            material = UsdShade.Material.Get(stage, copy)
            response = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
            response.CreateCompliantContactAccelerationSpringAttr(True)
            response.CreateCompliantContactStiffnessAttr(float(stiffness))
            response.CreateCompliantContactDampingAttr(float(damping))
            response.CreateRestitutionCombineModeAttr("min")
            response.CreateDampingCombineModeAttr("min")
            surfaces[original] = material
        binding.Bind(surfaces[original], materialPurpose="physics")
