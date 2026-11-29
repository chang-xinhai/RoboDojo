"""Apply the MJCF's two fingertip contact responses to disjoint PhysX shape pairs."""

from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade


# Least-squares normal force / penetration slope for 37 original 2F85-pad to
# fixed-support samples in 06-i01. The 37 observations span 3.02–66.19 N.
FIXED_PAD_STIFFNESS = 6_517_273.0


def apply_pad_material_pairs(robot):
    stage = robot.stage
    groups = {
        name: UsdPhysics.CollisionGroup.Define(stage, f"/World/PadMaterialPairs/{name}")
        for name in ("pad", "fixed_pad", "other_robot", "static", "wand")
    }

    def include(group, path):
        groups[group].GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(path)

    # All frozen static scene shapes use solmix=1e9, and all wand shapes use
    # solmix=1. PhysX binds compliant contact at the material level. A second
    # invisible box of identical dimensions lets us select the native response
    # per partner while representing every original collision pair exactly once.
    for left, right in (
        ("pad", "static"),
        ("fixed_pad", "wand"),
        ("fixed_pad", "other_robot"),
        ("fixed_pad", "pad"),
        ("fixed_pad", "fixed_pad"),
    ):
        groups[left].GetFilteredGroupsRel().AddTarget(groups[right].GetPath())
    for path in ("/World/Ground", "/World/Table", "/World/Wire", "/World/Deck"):
        include("static", path)
    include("wand", "/World/Wand")

    layer = stage.GetEditTarget().GetLayer()
    aliases = {}
    for path in list(robot.roles):
        collider = stage.GetPrimAtPath(path)
        if not collider.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if str(collider.GetParent().GetPath()) not in robot.jaw_paths.values():
            include("other_robot", path)
            continue
        include("pad", path)
        fixed_path = path + "_fixed"
        if not Sdf.CopySpec(layer, collider.GetPath(), layer, Sdf.Path(fixed_path)):
            raise RuntimeError(f"Unable to copy the fingertip collider at {path}")
        fixed = stage.GetPrimAtPath(fixed_path)
        geom_id = int(collider.GetName().removeprefix("geom_"))
        friction = float(robot.model.geom_friction[geom_id, 0])
        material = UsdShade.Material.Define(stage, f"/World/Robot/materials/fixed_mu_{round(friction * 10000)}")
        surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        surface.CreateStaticFrictionAttr(friction)
        surface.CreateDynamicFrictionAttr(friction)
        surface.CreateRestitutionAttr(0.0)
        contact = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        contact.CreateFrictionCombineModeAttr("max")
        contact.CreateCompliantContactStiffnessAttr(FIXED_PAD_STIFFNESS)
        contact.CreateCompliantContactDampingAttr(0.0)
        contact.CreateCompliantContactAccelerationSpringAttr(False)
        UsdShade.MaterialBindingAPI.Apply(fixed).Bind(material, materialPurpose="physics")
        include("fixed_pad", fixed_path)
        aliases[fixed_path] = path
        robot.roles[fixed_path] = "robot"
    return aliases
