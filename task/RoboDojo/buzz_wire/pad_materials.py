"""Apply the MJCF's two fingertip contact responses to disjoint PhysX shape pairs."""

from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade


# Least-squares normal force / penetration slope for 37 original 2F85-pad to
# fixed-support samples in 06-i01. The 37 observations span 3.02–66.19 N.
FIXED_PAD_STIFFNESS = 6_517_273.0


def apply_pad_material_pairs(robot):
    stage = robot.stage
    groups = {
        name: UsdPhysics.CollisionGroup.Define(stage, f"/World/PadMaterialPairs/{name}")
        for name in (
            "pad",
            "fixed_pad",
            "priority_pad",
            "ordinary_robot",
            "frictionless_robot",
            "static",
            "wand",
            "ordinary_wand",
        )
    }

    def include(group, path):
        groups[group].GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(path)

    # All frozen static scene shapes use solmix=1e9, and all wand shapes use
    # solmix=1. PhysX binds compliant contact at the material level. A second
    # invisible box of identical dimensions lets us select the native response
    # per partner while representing every original collision pair exactly once.
    for left, right in (
        ("pad", "static"),
        ("pad", "frictionless_robot"),
        ("fixed_pad", "wand"),
        ("fixed_pad", "ordinary_robot"),
        ("fixed_pad", "frictionless_robot"),
        ("fixed_pad", "ordinary_wand"),
        ("wand", "static"),
        ("wand", "ordinary_robot"),
        ("wand", "ordinary_wand"),
        ("ordinary_wand", "pad"),
        ("ordinary_wand", "frictionless_robot"),
        ("fixed_pad", "pad"),
        ("fixed_pad", "fixed_pad"),
    ):
        groups[left].GetFilteredGroupsRel().AddTarget(groups[right].GetPath())
    # Only the high-priority frictionless Robotiq links can contact this pad representation.
    for group in groups:
        if group != "frictionless_robot":
            groups["priority_pad"].GetFilteredGroupsRel().AddTarget(groups[group].GetPath())
    for path in ("/World/Ground", "/World/Table", "/World/Wire", "/World/Deck"):
        include("static", path)
    # The wand and supports have equal MuJoCo priority: sliding friction is
    # max(0.3, 1.0). Priority-1 frictionless robot links must still win over
    # the wand, and the finger pads have their own normal responses. Isolate
    # those partners so PhysX combines the actual source coefficients correctly.
    aliases = {}
    layer = stage.GetEditTarget().GetLayer()
    wand = stage.GetPrimAtPath("/World/Wand")
    ordinary_wand = UsdShade.Material.Define(stage, "/World/Wand/OrdinaryContact")
    response = PhysxSchema.PhysxMaterialAPI.Apply(ordinary_wand.GetPrim())
    response.CreateFrictionCombineModeAttr("max")
    ordinary_surface = UsdPhysics.MaterialAPI.Apply(ordinary_wand.GetPrim())
    source_surface = UsdPhysics.MaterialAPI(stage.GetPrimAtPath("/World/Wand/Friction"))
    ordinary_surface.CreateStaticFrictionAttr(source_surface.GetStaticFrictionAttr().Get())
    ordinary_surface.CreateDynamicFrictionAttr(source_surface.GetDynamicFrictionAttr().Get())
    ordinary_surface.CreateRestitutionAttr(source_surface.GetRestitutionAttr().Get())
    for source in list(wand.GetChildren()):
        if not source.HasAPI(UsdPhysics.CollisionAPI):
            continue
        original = str(source.GetPath())
        duplicate = original + "_ordinary"
        if not Sdf.CopySpec(layer, source.GetPath(), layer, Sdf.Path(duplicate)):
            raise RuntimeError(f"Unable to copy the wand contact shape at {original}")
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(duplicate)).Bind(ordinary_wand, materialPurpose="physics")
        include("wand", original)
        include("ordinary_wand", duplicate)
        aliases[duplicate] = original

    for path in list(robot.roles):
        collider = stage.GetPrimAtPath(path)
        if not collider.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if str(collider.GetParent().GetPath()) not in robot.jaw_paths.values():
            geom_id = int(collider.GetName().removeprefix("geom_"))
            no_friction = robot.model.geom_priority[geom_id] > 0 and robot.model.geom_condim[geom_id] == 1
            include("frictionless_robot" if no_friction else "ordinary_robot", path)
            continue
        include("pad", path)
        priority_path = path + "_priority"
        if not Sdf.CopySpec(layer, collider.GetPath(), layer, Sdf.Path(priority_path)):
            raise RuntimeError(f"Unable to copy the priority-pad collider at {path}")
        priority = stage.GetPrimAtPath(priority_path)
        frictionless = UsdShade.Material.Get(stage, "/World/Robot/materials/mu_0")
        UsdShade.MaterialBindingAPI.Apply(priority).Bind(frictionless, materialPurpose="physics")
        include("priority_pad", priority_path)
        aliases[priority_path] = path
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
