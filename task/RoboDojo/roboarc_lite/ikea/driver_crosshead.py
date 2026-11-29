"""Use the released normal response between the two screwdriver wings and the IKEA365 screw head."""
import numpy as np
from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

from .shade_contact import _exclude


def bind_driver_crosshead(env):
    model, author, stage = env.model, env.author, env.stage
    wings = [model.geom(f"screwdriver_wing{i}").id for i in range(2)]
    head = [g for g in range(model.ngeom) if model.geom(g).name.startswith("same_screw_head_")]
    driver_id, screw_id = model.body("screwdriver").id, model.body("same_screw").id
    if (len(head) != 9 or model.npair or any(model.geom_bodyid[g] != driver_id for g in wings)
            or any(model.geom_bodyid[g] != screw_id for g in head)):
        raise ValueError("Unexpected IKEA365 driver or screw-head geometry")
    for wing in wings:
        for face in head:
            if not (model.geom_contype[wing] & model.geom_conaffinity[face]
                    or model.geom_contype[face] & model.geom_conaffinity[wing]):
                raise ValueError("The released driver-wing and screw-head pair is disabled")

    first = wings[0]
    fields = (model.geom_priority, model.geom_solref, model.geom_solimp, model.geom_solmix,
              model.geom_condim, model.geom_friction, model.geom_margin, model.geom_gap)
    if (model.geom_condim[first] != 3 or model.geom_margin[first] or model.geom_gap[first]
            or any(not np.array_equal(field[g], field[first]) for field in fields for g in wings + head)):
        raise ValueError("Unexpected IKEA365 crosshead contact parameters")

    tau, damping_ratio = model.geom_solref[first]
    minimum, maximum = model.geom_solimp[first, :2]
    tau = max(tau, 2 * model.opt.timestep)
    inverse_weight = sum(model.body_invweight0[bid, 0] for bid in (driver_id, screw_id))
    resistance = inverse_weight * (1 - minimum) / minimum
    stiffness = minimum / (resistance * (maximum * tau * damping_ratio) ** 2)
    damping = 2 / (resistance * maximum * tau)

    layer = stage.GetEditTarget().GetLayer()
    all_paths = set(author.shape_ids)
    faces = {p for p, g in author.shape_ids.items() if g in head}
    wing_paths = {p: g for p, g in author.shape_ids.items() if g in wings}
    aliases = {}
    for ix, (path, g) in enumerate(wing_paths.items()):
        original = Sdf.Path(path)
        alias = original.ReplaceName(original.name + "_crossheadOnly")
        if not Sdf.CopySpec(layer, original, layer, alias):
            raise RuntimeError(f"Could not copy IKEA365 driver wing {original}")
        copy = stage.GetPrimAtPath(alias)
        UsdGeom.Imageable(copy).MakeInvisible()
        bound = UsdShade.MaterialBindingAPI(copy).ComputeBoundMaterial("physics")[0]
        material_path = Sdf.Path(f"/World/MJCF/materials/driverWingCrosshead{ix}")
        if not Sdf.CopySpec(layer, bound.GetPath(), layer, material_path):
            raise RuntimeError(f"Could not copy the contact material of {original}")
        material = UsdShade.Material.Get(stage, material_path)
        response = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        response.CreateCompliantContactAccelerationSpringAttr(False)
        response.CreateCompliantContactStiffnessAttr(float(stiffness))
        response.CreateCompliantContactDampingAttr(float(damping))
        response.CreateRestitutionCombineModeAttr("min")
        response.CreateDampingCombineModeAttr("min")
        UsdShade.MaterialBindingAPI.Apply(copy).Bind(material, materialPurpose="physics")
        aliases[path] = str(alias)
        author.shape_ids[str(alias)] = g

    added = set(aliases.values())
    for original, alias in aliases.items():
        _exclude(author, original, faces)
        _exclude(author, alias, (all_paths | added) - faces - {alias})
    for g in wings:
        author.shape_parts[g] = (*author.collider_paths(g), *(p for p in added if author.shape_ids[p] == g))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.CollisionGroup):
            members = UsdPhysics.CollisionGroup(prim).GetCollidersCollectionAPI().GetIncludesRel()
            for target in list(members.GetTargets()):
                if str(target) in aliases:
                    members.AddTarget(Sdf.Path(aliases[str(target)]))

    env.crosshead_route = dict(source_wings=wings, source_crosshead=head, real_wing_leaves=sorted(added),
                               real_crosshead_leaves=sorted(faces), published_normal_K_N_m=stiffness,
                               published_normal_C_Ns_m=damping, matched_sham=False)
