"""Resolve the released wire-jig and gripper-link material priority in PhysX's pair solver."""
import mujoco
from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade


def _source_pairs(model, gids):
    """Select only currently eligible cross-priority pairs for which plain maximum friction is incorrect."""
    explicit = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
    excluded = set(map(int, model.exclude_signature))
    flags = int(model.opt.disableflags)
    filter_parent = not flags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    selected = {}
    high = [g for g in gids if model.geom_priority[g] > 0]
    for g in high:
        body = int(model.geom_bodyid[g])
        weld = int(model.body_weldid[body])
        peers = []
        for h in gids:
            if model.geom_priority[h] >= model.geom_priority[g] or model.geom_friction[h, 0] <= model.geom_friction[g, 0]:
                continue
            if tuple(sorted((g, h))) in explicit:
                continue
            if not ((model.geom_contype[g] & model.geom_conaffinity[h]) | (model.geom_contype[h] & model.geom_conaffinity[g])):
                continue
            other = int(model.geom_bodyid[h])
            other_weld = int(model.body_weldid[other])
            lo, hi = sorted((body, other))
            if weld == other_weld or ((lo << 16) | hi) in excluded:
                continue
            if filter_parent and weld and other_weld:
                if (weld == model.body_weldid[model.body_parentid[other_weld]] or
                        other_weld == model.body_weldid[model.body_parentid[weld]]):
                    continue
            peers.append(h)
        if peers:
            selected[g] = peers
    return selected


def _copy_shape(author, geom, source_path, material, layer):
    original = Sdf.Path(source_path)
    path = original.ReplaceName(original.name + '_priority')
    if not Sdf.CopySpec(layer, original, layer, path):
        raise RuntimeError(f'Could not copy physics collider {original}')
    prim = author.stage.GetPrimAtPath(path)
    UsdGeom.Imageable(prim).MakeInvisible()
    UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets([])
    if material:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose='physics')
    author.shape_ids[str(path)] = geom
    return path


def apply_source_priority(env, selected=None):
    """Route each affected interaction through one colliding pair with its source friction.

    Each original collider retains its ordinary partners. Its collocated physics-only shape
    interacts exclusively with the opposite priority group's shapes. Explicit source pairs,
    intra-body exclusions, and the ordinary partners' materials keep their original routes.
    The contact reader maps both shape paths to the same published geometry identifier.
    """
    author = env.author
    if selected is None:
        selected = _source_pairs(env.model, tuple(author.shapes))
    if not selected:
        return {}
    mus = {float(env.model.geom_friction[g, 0]) for g in selected}
    if len(mus) != 1:
        raise ValueError('These released tasks use one overriding friction coefficient per scene')
    mu = mus.pop()
    layer = env.stage.GetRootLayer()
    groups = env.stage.GetPrimAtPath('/World/MJCF/groups')
    existing = [prim.GetPath() for prim in groups.GetChildren() if prim.IsA(UsdPhysics.CollisionGroup)]
    high = UsdPhysics.CollisionGroup.Define(env.stage, groups.GetPath().AppendChild('priority'))
    low = UsdPhysics.CollisionGroup.Define(env.stage, groups.GetPath().AppendChild('priority_peers'))
    for group in (high, low):
        group.CreateFilteredGroupsRel().SetTargets([*existing, group.GetPath()])
    parts = getattr(author, "collider_paths", lambda geom: (author.shapes[geom],))
    materials = {}
    clones = {}
    for h in sorted({v for peers in selected.values() for v in peers}):
        clones[h] = []
        for source_path in parts(h):
            prim = env.stage.GetPrimAtPath(source_path)
            original = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0].GetPath()
            if original not in materials:
                path = original.ReplaceName(original.name + "_priority")
                if not Sdf.CopySpec(layer, original, layer, path):
                    raise RuntimeError(f"Could not copy physics material {original}")
                material = UsdShade.Material(env.stage.GetPrimAtPath(path))
                surface = UsdPhysics.MaterialAPI(material.GetPrim())
                surface.GetStaticFrictionAttr().Set(mu)
                surface.GetDynamicFrictionAttr().Set(mu)
                materials[original] = material
            clones[h].append(_copy_shape(author, h, source_path, materials[original], layer))
    low_paths = [path for group in clones.values() for path in group]
    low.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(low_paths)
    high_paths = []
    for g, peers in selected.items():
        peer_paths = [Sdf.Path(path) for h in peers for path in parts(h)]
        permitted = set(peers)
        blocked_copies = [path for h, paths in clones.items() if h not in permitted for path in paths]
        for source_path in parts(g):
            path = _copy_shape(author, g, source_path, None, layer)
            high_paths.append(path)
            prim = env.stage.GetPrimAtPath(source_path)
            reject = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
            reject.SetTargets([*reject.GetTargets(), *peer_paths])
            isolated = env.stage.GetPrimAtPath(path)
            UsdPhysics.FilteredPairsAPI(isolated).GetFilteredPairsRel().SetTargets(blocked_copies)
    high.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(high_paths)
    return {
        "source_priority": {env.model.geom(g).name or str(g): len(peers) for g, peers in selected.items()},
        "effective_sliding_friction": mu,
        "pairs": sum(map(len, selected.values())),
        "isolated_high_colliders": len(high_paths),
        "isolated_peer_colliders": len(low_paths),
    }
