"""Apply the source gripper-link friction priority while keeping the puzzle's dominant material single-shaped."""

from collections import Counter

from pxr import PhysxSchema, Sdf, UsdShade

from ..deformable.priority_material import _source_pairs, apply_source_priority


def apply_robotiq_priority(env):
    model, author = env.model, env.author
    pairs = _source_pairs(model, tuple(author.shapes))
    if not pairs:
        return {}
    if any(model.geom_priority[g] != 1 or model.geom_friction[g, 0] != 0 for g in pairs):
        raise ValueError("Expected the released frictionless Robotiq priority links")
    normal = [gid for gid in author.shapes if model.geom_priority[gid] == 0]
    common_mu = Counter(float(model.geom_friction[gid, 0]) for gid in normal).most_common(1)[0][0]
    overrides = {}
    layer = env.stage.GetRootLayer()
    for gid, path in author.shapes.items():
        high = gid in pairs
        if not high and model.geom_friction[gid, 0] != common_mu:
            continue
        binding = UsdShade.MaterialBindingAPI(env.stage.GetPrimAtPath(path))
        previous = binding.ComputeBoundMaterial("physics")[0].GetPath()
        if previous not in overrides:
            new = previous.ReplaceName(previous.name + "_ordinary_mix")
            if not Sdf.CopySpec(layer, previous, layer, new):
                raise RuntimeError(f"Failed to copy {previous}")
            mat = UsdShade.Material.Get(env.stage, new)
            PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(
                "min" if high else "average"
            )
            overrides[previous] = mat
        binding.Bind(overrides[previous], materialPurpose="physics")
    # Average on equal ordinary coefficients returns that coefficient. For mixed
    # ordinary materials a nonmodal partner always selects max. A high-priority
    # zero uses min against the modal average, while its other peers are isolated.
    remaining = {g: [h for h in peers if model.geom_friction[h, 0] != common_mu] for g, peers in pairs.items()}
    override = apply_source_priority(env, selected={g: hs for g, hs in remaining.items() if hs})
    return dict(modal_mu=common_mu, total_source_priority_pairs=sum(map(len, pairs.values())), isolated=override)
