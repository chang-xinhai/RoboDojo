"""Map the two sliding-friction levels of the released clock to native PhysX pair mixing."""

from pxr import PhysxSchema, Sdf, UsdShade


def apply_priority_friction(author):
    model = author.m
    priorities = {model.geom_priority[g] for g in author.shapes}
    levels = {float(model.geom_friction[g, 0]) for g in author.shapes}
    if len(priorities) != 2 or len(levels) != 2 or model.npair:
        return
    high_priority = max(priorities)
    low_mu, high_mu = sorted(levels)
    if any(model.geom_friction[g, 0] != low_mu for g in author.shapes if model.geom_priority[g] == high_priority):
        return

    # SDK combine-mode precedence is max > min > average. Ordinary low-mu
    # shapes retain max. An ordinary high/high pair averages identical values.
    # A high-priority low-mu shape chooses min against ordinary high-mu.
    layer = author.stage.GetRootLayer()
    overrides = {}
    for g, path in author.shapes.items():
        high = model.geom_priority[g] == high_priority
        if not high and model.geom_friction[g, 0] != high_mu:
            continue
        binding = UsdShade.MaterialBindingAPI(author.stage.GetPrimAtPath(path))
        material = binding.ComputeBoundMaterial("physics")[0]
        prim = material.GetPrim()
        if high:
            original = material.GetPath()
            if original not in overrides:
                copy = original.ReplaceName(original.name + "_higher_priority")
                if not Sdf.CopySpec(layer, original, layer, copy):
                    raise RuntimeError(f"Could not copy source-priority material {original}")
                overrides[original] = UsdShade.Material.Get(author.stage, copy)
            material = overrides[original]
            binding.Bind(material, materialPurpose="physics")
            prim = material.GetPrim()
        PhysxSchema.PhysxMaterialAPI.Apply(prim).CreateFrictionCombineModeAttr("min" if high else "average")
