"""Source-normalized normal and single-anchor spin response for the SVALLET shade grip."""

import mujoco
import numpy as np
from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade


def _exclude(author, path, excluded):
    prim = author.stage.GetPrimAtPath(path)
    relation = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
    targets = set(map(str, relation.GetTargets())) | excluded
    relation.SetTargets([Sdf.Path(item) for item in sorted(targets)])
    author.live_masks.initial_pair_targets[str(path)] = targets


def _material(env, pad, shade):
    m = env.model
    if not all(
        np.array_equal(values[pad], values[shade])
        for values in (m.geom_solref, m.geom_solimp, m.geom_priority, m.geom_solmix, m.geom_margin, m.geom_gap)
    ):
        raise ValueError("SVALLET pad and shade contact parameters differ from the calibrated release")
    tau, zeta = m.geom_solref[pad]
    impedance, maximum = m.geom_solimp[pad, :2]
    tau = max(tau, 2.0 * m.opt.timestep)
    inverse_weight = sum(m.body_invweight0[m.geom_bodyid[g], 0] for g in (pad, shade))
    resistance = inverse_weight * (1.0 - impedance) / impedance
    stiffness = impedance / (resistance * (maximum * tau * zeta) ** 2)
    damping = 2.0 / (maximum * tau * resistance)
    slide, spin = np.maximum(m.geom_friction[pad], m.geom_friction[shade])[:2]

    material = UsdShade.Material.Define(env.stage, f"/World/MJCF/materials/svalletShadePad{pad}")
    original = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    original.CreateStaticFrictionAttr(float(m.geom_friction[pad, 0]))
    original.CreateDynamicFrictionAttr(float(m.geom_friction[pad, 0]))
    original.CreateRestitutionAttr(0.0)
    compliant = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    compliant.CreateFrictionCombineModeAttr("max")
    compliant.CreateRestitutionCombineModeAttr("min")
    compliant.CreateDampingCombineModeAttr("min")
    compliant.CreateCompliantContactAccelerationSpringAttr(False)
    compliant.CreateCompliantContactStiffnessAttr(float(stiffness))
    compliant.CreateCompliantContactDampingAttr(float(damping))
    return material, float(spin / slide)


def bind_shade_pads(env):
    m, author = env.model, env.author
    jaw_ids = {m.body(name).id for name in ("left_left_finger_link", "left_right_finger_link")}
    pads = [g for g in range(m.ngeom) if m.geom_bodyid[g] in jaw_ids and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    shade = m.body("shade").id
    shell = {int(g) for g in np.flatnonzero(m.geom_bodyid == shade) if m.geom_contype[g] or m.geom_conaffinity[g]}
    exemplar = min(shell)
    law = (m.geom_type, m.geom_friction, m.geom_condim, m.geom_priority, m.geom_solref, m.geom_solimp,
           m.geom_solmix, m.geom_margin, m.geom_gap)
    if len(pads) != 6 or len(shell) != 151 or not all(
        np.array_equal(field[g], field[exemplar]) for g in shell for field in law
    ):
        raise ValueError("Unexpected SVALLET collision surfaces for the single-anchor shade grip")
    if m.npair or not all(m.geom_condim[p] == 4 and m.geom_condim[exemplar] == 3 for p in pads):
        raise ValueError("Expected the published four-dimensional SVALLET shade contact")

    prior_paths = dict(author.shape_ids)
    layer = env.stage.GetEditTarget().GetLayer()
    aliases = {}
    routes = {}
    for pad in pads:
        eligible = {g for g in shell if m.geom_contype[pad] & m.geom_conaffinity[g] or m.geom_contype[g] & m.geom_conaffinity[pad]}
        partner_paths = {p for p, g in prior_paths.items() if g in eligible}
        material, radius = _material(env, pad, exemplar)
        members = tuple(author.collider_paths(pad))
        for original in members:
            path = Sdf.Path(original)
            alias = path.ReplaceName(path.name + "_shadeGrip")
            if not Sdf.CopySpec(layer, path, layer, alias):
                raise RuntimeError(f"Could not preserve the original SVALLET sphere {original}")
            prim = env.stage.GetPrimAtPath(alias)
            UsdGeom.Imageable(prim).MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            _exclude(author, path, partner_paths)
            _exclude(author, alias, set(prior_paths) - partner_paths)
            aliases[original] = str(alias)
            routes[str(alias)] = (original, eligible, radius)
            author.shape_ids[str(alias)] = pad
        author.shape_parts[pad] = (*members, *(aliases[p] for p in members))
    for prim in env.stage.Traverse():
        if prim.IsA(UsdPhysics.CollisionGroup):
            members = UsdPhysics.CollisionGroup(prim).GetCollidersCollectionAPI().GetIncludesRel()
            for original in members.GetTargets():
                if str(original) in aliases:
                    members.AddTarget(Sdf.Path(aliases[str(original)]))
    env.shade_grip_routes = routes


def finalize_shade_pads(env):
    """Repeat the exclusions on the finished shape graph, including partitioned hulls."""
    author = env.author
    for alias, (original, eligible, radius) in env.shade_grip_routes.items():
        _exclude(author, original, {p for p, g in author.shape_ids.items() if g in eligible})
        _exclude(author, alias, {p for p, g in author.shape_ids.items() if g not in eligible and p != alias})
        collision = PhysxSchema.PhysxCollisionAPI.Apply(env.stage.GetPrimAtPath(alias))
        collision.CreateTorsionalPatchRadiusAttr(0.0)
        collision.CreateMinTorsionalPatchRadiusAttr(radius)
    env.native_spin_colliders = frozenset(env.shade_grip_routes)
    env.native_spin_pairs = frozenset(
        tuple(sorted((alias, path)))
        for alias, (_, eligible, _) in env.shade_grip_routes.items()
        for path, geometry_id in author.shape_ids.items()
        if geometry_id in eligible
    )
