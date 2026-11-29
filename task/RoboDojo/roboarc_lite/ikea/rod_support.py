"""Bind the STEGESUND rod's measured normal compliance only at its four supporting faces."""

from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade

SUPPORTS = ("half_A/g029", "half_A/g060", "half_B/g029", "half_B/g060")
# One-body release sphere at the rod mass and timestep. Equilibrium load/depth
# fixes stiffness; first-step force change under relative speed fixes damping.
STIFFNESS_N_M = 55_443.57787940548
DAMPING_NS_M = 60.981454751608595


def bind_rod_support(author):
    model, stage = author.m, author.stage
    rod = model.geom("rod/g000").id
    supports = {model.geom(name).id for name in SUPPORTS}
    hard = tuple(author.collider_paths(rod))
    source_paths = dict(author.shape_ids)
    support_paths = {p for p, g in source_paths.items() if g in supports}
    other_paths = {p for p, g in source_paths.items() if g != rod and g not in supports}
    layer = stage.GetEditTarget().GetLayer()
    material = UsdShade.Material.Define(stage, "/World/MJCF/materials/stegesundRodSupport")
    prim = material.GetPrim()
    original = UsdPhysics.MaterialAPI.Apply(prim)
    mu = float(model.geom_friction[rod, 0])
    original.CreateStaticFrictionAttr(mu)
    original.CreateDynamicFrictionAttr(mu)
    original.CreateRestitutionAttr(0.0)
    compliant = PhysxSchema.PhysxMaterialAPI.Apply(prim)
    compliant.CreateFrictionCombineModeAttr("max")
    compliant.CreateRestitutionCombineModeAttr("min")
    compliant.CreateDampingCombineModeAttr("min")
    compliant.CreateCompliantContactAccelerationSpringAttr(False)
    compliant.CreateCompliantContactStiffnessAttr(STIFFNESS_N_M)
    compliant.CreateCompliantContactDampingAttr(DAMPING_NS_M)

    aliases = {}
    for original_path in hard:
        path = Sdf.Path(original_path)
        alias = path.ReplaceName(path.name + "_rodSupport")
        if not Sdf.CopySpec(layer, path, layer, alias):
            raise RuntimeError(f"Could not preserve the source rod collision cell {path}")
        aliases[original_path] = str(alias)
        author.shape_ids[str(alias)] = rod
        physics = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(alias))
        physics.Bind(material, materialPurpose="physics")
        for member, excluded in ((path, support_paths), (alias, other_paths)):
            api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(member))
            rel = api.CreateFilteredPairsRel()
            retained = {str(p) for p in rel.GetTargets()} | excluded
            rel.SetTargets([Sdf.Path(p) for p in sorted(retained)])
            author.live_masks.initial_pair_targets[str(member)] = retained

    author.shape_parts[rod] = (*hard, *aliases.values())
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.CollisionGroup):
            members = UsdPhysics.CollisionGroup(p).GetCollidersCollectionAPI().GetIncludesRel()
            for path in members.GetTargets():
                alias = aliases.get(str(path))
                if alias:
                    members.AddTarget(Sdf.Path(alias))
