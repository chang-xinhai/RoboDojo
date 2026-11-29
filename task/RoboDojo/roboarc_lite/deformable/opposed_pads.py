"""Source-calibrated normal compliance for opposed ALOHA fingertip spheres."""

from itertools import product

import mujoco
import numpy as np
from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

# Fitted to the released opposed pair on the complete ALOHA articulation.
# Its pad-to-object contacts have independently authored materials and mixing.
STIFFNESS_N_M = 18_500.0
DAMPING_NS_M = 100.0


def _source_pairs(author):
    m = author.m
    by_name = {m.geom(g).name: g for g in author.shapes}
    hands = {}
    for arm, side in product(("left", "right"), repeat=2):
        names = [f"{arm}/{side}_g{i}" for i in range(3)]
        if any(name not in by_name for name in names):
            return []
        hands[arm, side] = [by_name[name] for name in names]

    # These checks distinguish the validated 0.6 mm balls from other jaw models.
    ids = np.array([g for pads in hands.values() for g in pads])
    if not (
        np.all(m.geom_type[ids] == mujoco.mjtGeom.mjGEOM_SPHERE)
        and np.allclose(m.geom_size[ids, 0], 0.0006)
        and np.all(m.geom_condim[ids] == 6)
        and np.allclose(m.geom_solref[ids], [0.005, 2.0])
        and np.allclose(m.geom_solimp[ids], [0.95, 0.95, 0.001, 0.5, 2.0])
        and np.allclose(m.geom_friction[ids], [1.0, 0.005, 0.0005])
    ):
        return []

    explicit = {tuple(sorted((int(a), int(b)))) for a, b in zip(m.pair_geom1, m.pair_geom2)}
    excluded = set(map(int, m.exclude_signature))
    pairs = []
    for arm in ("left", "right"):
        for left, right in product(hands[arm, "left"], hands[arm, "right"]):
            b1, b2 = sorted(m.geom_bodyid[[left, right]])
            if ((b1 << 16) | b2) in excluded or m.body_weldid[b1] == m.body_weldid[b2]:
                continue
            if tuple(sorted((left, right))) in explicit:
                continue
            if (m.geom_contype[left] & m.geom_conaffinity[right]) or (m.geom_contype[right] & m.geom_conaffinity[left]):
                pairs.append((left, right))
    return pairs


def _add_permanent_vetoes(author, path, targets):
    """Keep the material route through mechanism mask changes and their restoration."""
    rel = UsdPhysics.FilteredPairsAPI.Apply(author.stage.GetPrimAtPath(path)).CreateFilteredPairsRel()
    existing = set(map(str, rel.GetTargets()))
    extra = set(map(str, targets))
    # A cached initial set excludes any currently active, temporary gate vetoes.
    initial = author.live_masks.initial_pair_targets.setdefault(str(path), existing.copy())
    initial.update(extra)
    rel.SetTargets(sorted(existing | extra))


def apply_opposed_pad_response(env):
    """Isolate same-hand pad contact, preserving ordinary self- and object routes.

    Ordinary shapes keep their existing material, priority, and group membership.
    A hidden sphere on each pad participates only in the source-allowed opposed
    pairs. Registering its original geometry ID also preserves angular friction,
    grasp/contact reports, and the public task's contact roles.
    """
    a = env.author
    pairs = _source_pairs(a)
    if not pairs:
        return ()

    stage = env.stage
    layer = stage.GetRootLayer()
    material = UsdShade.Material.Define(stage, "/World/MJCF/materials/opposedFinger")
    surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    surface.CreateStaticFrictionAttr(1.0)
    surface.CreateDynamicFrictionAttr(1.0)
    surface.CreateRestitutionAttr(0.0)
    law = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    law.CreateFrictionCombineModeAttr("max")
    law.CreateCompliantContactAccelerationSpringAttr(False)
    law.CreateCompliantContactStiffnessAttr(STIFFNESS_N_M)
    law.CreateCompliantContactDampingAttr(DAMPING_NS_M)

    group_root = stage.GetPrimAtPath("/World/MJCF/groups")
    existing = [p.GetPath() for p in group_root.GetChildren() if p.IsA(UsdPhysics.CollisionGroup)]
    originals = {g: Sdf.Path(a.shapes[g]) for pair in pairs for g in pair}
    copies = {}
    for side, label in enumerate(("Left", "Right")):
        group = UsdPhysics.CollisionGroup.Define(stage, group_root.GetPath().AppendChild("opposedPad" + label))
        group.CreateFilteredGroupsRel().SetTargets([*existing, group.GetPath()])
        paths = []
        for g in sorted({pair[side] for pair in pairs}):
            original = originals[g]
            path = original.ReplaceName(original.name + "_opposed")
            if not Sdf.CopySpec(layer, original, layer, path):
                raise RuntimeError(f"Could not copy ALOHA pad collider {original}")
            prim = stage.GetPrimAtPath(path)
            UsdGeom.Imageable(prim).MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets([])
            a.shape_parts[g] = (*a.collider_paths(g), str(path))
            a.shape_ids[str(path)] = g
            copies[g] = path
            paths.append(path)
        group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(paths)

    right_pads = {right for _, right in pairs}
    for left in sorted({left for left, _ in pairs}):
        allowed = {opposite for pad, opposite in pairs if pad == left}
        # Ordinary/ordinary contacts for these specific pairs now use exactly
        # one copy/copy route. All existing vetoes of the originals survive.
        _add_permanent_vetoes(a, originals[left], (originals[r] for r in allowed))
        _add_permanent_vetoes(a, copies[left], (copies[r] for r in right_pads - allowed))
    return tuple(pairs)
