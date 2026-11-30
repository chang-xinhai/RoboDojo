"""Give the two screw heads their measured housing response only against the four source housings."""

from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

from ..deformable.opposed_pads import _add_permanent_vetoes


def apply_screw_pairs(env):
    """Preserve existing material for every permitted peer outside the finger housings."""
    bound = {}
    author = env.author
    m = env.model
    stage = env.stage

    def physical(prim):
        return UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]

    sid = int(m.geom("left/left_g2").id)
    spring = PhysxSchema.PhysxMaterialAPI(physical(stage.GetPrimAtPath(author.shapes[sid])).GetPrim())
    body_ids = {int(m.body(f"{arm}/{side}_finger_link").id) for arm in ("left", "right") for side in ("left", "right")}
    housing = {
        g
        for g in author.shapes
        if m.geom_bodyid[g] in body_ids and m.geom_type[g] == 7 and "custom_finger_" in m.mesh(m.geom_dataid[g]).name
    }
    if len(housing) != 4 or {int(m.geom_bodyid[g]) for g in housing} != body_ids:
        raise ValueError("Clock requires one source housing mesh on each ALOHA finger")
    peers = {str(j) for g in housing for j in author.collider_paths(g)}
    groups = [
        UsdPhysics.CollisionGroup(p)
        for p in stage.GetPrimAtPath("/World/MJCF/groups").GetChildren()
        if p.IsA(UsdPhysics.CollisionGroup)
    ]
    routed = {}
    for screw in ("screw1", "screw2"):
        g = int(m.geom("clock::" + screw + "_head").id)
        originals = tuple(author.collider_paths(g))
        if not originals:
            raise RuntimeError(f"Clock screw head {g} has no physical shape")
        old = physical(stage.GetPrimAtPath(originals[0]))
        target = old.GetPath().ReplaceName("screwHeadOnlyAgainstHousing" + str(g))
        if not Sdf.CopySpec(stage.GetRootLayer(), old.GetPath(), stage.GetRootLayer(), target):
            raise RuntimeError(f"Could not copy clock screw-head material to {target}")
        mat = UsdShade.Material.Get(stage, target)
        law = PhysxSchema.PhysxMaterialAPI(mat.GetPrim())
        law.CreateCompliantContactAccelerationSpringAttr(True)
        law.CreateCompliantContactStiffnessAttr(spring.GetCompliantContactStiffnessAttr().Get())
        law.CreateCompliantContactDampingAttr(spring.GetCompliantContactDampingAttr().Get())
        alternates = []
        for original in originals:
            path = Sdf.Path(original)
            if physical(stage.GetPrimAtPath(path)).GetPath() != old.GetPath():
                raise ValueError(f"Unexpected mixed source materials on {screw}")
            alt = path.ReplaceName(path.name + "_onlyFingerHousing")
            if not Sdf.CopySpec(stage.GetRootLayer(), path, stage.GetRootLayer(), alt):
                raise RuntimeError(f"Could not copy clock screw-head shape {path}")
            clone = stage.GetPrimAtPath(alt)
            UsdGeom.Imageable(clone).MakeInvisible()
            UsdShade.MaterialBindingAPI.Apply(clone).Bind(mat, materialPurpose="physics")
            for group in groups:
                rel = group.GetCollidersCollectionAPI().GetIncludesRel()
                if path in rel.GetTargets():
                    rel.AddTarget(alt)
            author.shape_ids[str(alt)] = g
            routed[original] = str(alt)
            alternates.append(str(alt))
        author.shape_parts[g] = (*originals, *alternates)
        bound[screw] = dict(
            gid=g,
            source_leaves=originals,
            routed_leaves=alternates,
            housing=sorted(peers),
            source_material=old.GetPath().pathString,
            target_material=str(target),
            stiffness=law.GetCompliantContactStiffnessAttr().Get(),
            damping=law.GetCompliantContactDampingAttr().Get(),
            mu=mat.GetPrim().GetAttribute("physics:dynamicFriction").Get(),
        )
    others = set(author.shape_ids).difference(peers)
    for original, alternate in routed.items():
        _add_permanent_vetoes(author, original, peers)
        _add_permanent_vetoes(author, alternate, others - {alternate})
    return bound
