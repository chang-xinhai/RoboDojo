"""Bind the two released Orbits normal contact laws to their existing PhysX shapes."""

import mujoco
import numpy as np
from pxr import PhysxSchema, Sdf, UsdShade


def apply_orbits_object_contact(env):
    m, author, stage = env.model, env.author, env.stage
    gids = np.array(sorted(set(author.shape_ids.values())), dtype=int)
    if m.npair or np.ptp(m.geom_priority[gids]) != 0:
        raise ValueError("Expected implicit Orbits contacts with one priority")
    positive = m.geom_solmix > 0
    coeff = {}
    for group in (False, True):
        row = gids[positive[gids] == group]
        if not len(row):
            raise ValueError("Expected both Orbits contact coefficient groups")
        ref, imp = m.geom_solref[row[0]], m.geom_solimp[row[0]]
        if not np.all(m.geom_solref[row] == ref) or not np.all(m.geom_solimp[row] == imp):
            raise ValueError("Orbits normal law varies within a material mixing group")
        tau, ratio = ref
        low, high = imp[:2]
        if not (tau > 0 and ratio > 0 and 0 < low <= high < 1):
            raise ValueError("Expected valid positive-time-constant material coefficients")
        if not m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE):
            tau = max(tau, 2 * env.sub_dt)
        regularizer = (1 - low) / low
        coeff[group] = (low / (regularizer * (high * tau * ratio)**2), 2 / (regularizer * high * tau))
    if np.any(np.asarray(coeff[True]) < coeff[False]):
        raise ValueError("A positive-weight Orbits material must dominate both combined coefficients")

    layer = stage.GetRootLayer()
    copies = {}
    counts = [0, 0]
    excluded = []
    for path, gid in author.shape_ids.items():
        surface = stage.GetPrimAtPath(path)
        binding = UsdShade.MaterialBindingAPI(surface)
        material = binding.ComputeBoundMaterial("physics")[0]
        old = material.GetPath()
        if old.name == "opposedFinger":
            # The opposed finger spheres already have their own isolated pressure response.
            excluded.append(path)
            continue
        previous = material.GetPrim().GetAttribute("physxMaterial:compliantContactStiffness")
        if previous and (previous.Get() or 0) > 0:
            raise ValueError(f"Unexpected compliant material on {path}")
        group = bool(positive[gid])
        key = (old, group)
        if key not in copies:
            name = old.name + ("_orbits_object_response" if group else "_orbits_support_response")
            new = old.ReplaceName(name)
            if not Sdf.CopySpec(layer, old, layer, new):
                raise RuntimeError(f"Could not copy the physical material {old}")
            mat = UsdShade.Material(stage.GetPrimAtPath(new))
            sdk = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            sdk.CreateCompliantContactAccelerationSpringAttr(True)
            stiffness, damping = coeff[group]
            sdk.CreateCompliantContactStiffnessAttr(float(stiffness))
            sdk.CreateCompliantContactDampingAttr(float(damping))
            # PhysX encodes stiffness as negative restitution. Select larger
            # stiffness and damping for the mixed pair using their respective signs.
            sdk.CreateRestitutionCombineModeAttr("min")
            sdk.CreateDampingCombineModeAttr("max")
            copies[key] = mat
        binding.Bind(copies[key], materialPurpose="physics")
        counts[group] += 1
    return {
        "ordinary_shapes": counts[0], "object_shapes": counts[1], "opposed_shapes": excluded,
        "acceleration_stiffness_and_damping": {str(k): list(v) for k, v in coeff.items()},
    }
