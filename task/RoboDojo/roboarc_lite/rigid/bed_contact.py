"""Route the original finger housing and square-bolt shank materials by pair."""

import mujoco
from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

from ..deformable.opposed_pads import _add_permanent_vetoes


def route_housing_contacts(env):
    author, model, stage = env.author, env.model, env.stage
    groups = [
        UsdPhysics.CollisionGroup(prim).GetCollidersCollectionAPI().GetIncludesRel()
        for prim in stage.GetPrimAtPath("/World/MJCF/groups").GetChildren()
        if prim.IsA(UsdPhysics.CollisionGroup)
    ]
    source_housing_bodies = {
        int(model.body(f"{arm}/{side}_finger_link").id)
        for arm in ("left", "right")
        for side in ("left", "right")
    }
    housings = {
        geom
        for geom in author.shapes
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        and model.geom_bodyid[geom] in source_housing_bodies
        and "custom_finger_" in model.mesh(model.geom_dataid[geom]).name
        and (model.geom_contype[geom] or model.geom_conaffinity[geom])
    }
    if (len(housings) != 4
            or {int(model.geom_bodyid[geom]) for geom in housings} != source_housing_bodies
            or any(model.geom_solmix[geom] != 0 for geom in housings)):
        raise ValueError("Expected the four source finger housing meshes with zero solmix")
    physical_paths = {geom: tuple(map(str, author.collider_paths(geom))) for geom in housings}
    for geom, paths in physical_paths.items():
        if not paths or any(
            author.shape_ids.get(path) != geom
            or not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI)
            for path in paths
        ):
            raise ValueError(f"Expected registered collision leaves for source finger housing {geom}")
    peers = {path for paths in physical_paths.values() for path in paths}
    routed, report = {}, {}
    identities = [
        dict(geom_id=int(g), geom_name=model.geom(g).name, body=model.body(model.geom_bodyid[g]).name,
             mesh=model.mesh(model.geom_dataid[g]).name, shape_paths=list(physical_paths[g]))
        for g in sorted(housings)
    ]
    # Both source geometries register their housing-only leaf. The key keeps
    # its inherited material and original filter-order route.
    for name in ("bolt::bolt_shank", "key::key_long"):
        geom = int(model.geom(name).id)
        if model.geom_solmix[geom] != 1:
            raise ValueError(f"Expected the original source material priority on {name}")
        tau, ratio = model.geom_solref[geom]
        low, high = model.geom_solimp[geom, :2]
        resistance = (1 - low) / low
        stiffness = low / (resistance * (high * tau * ratio)**2)
        damping = 2 / (resistance * high * tau)
        originals = tuple(author.collider_paths(geom))
        alternates = []
        for original in originals:
            path = Sdf.Path(original)
            other = path.ReplaceName(path.name + "_againstSourceHousing")
            if not Sdf.CopySpec(stage.GetRootLayer(), path, stage.GetRootLayer(), other):
                raise RuntimeError(f"Could not copy collision leaf {path}")
            prim = stage.GetPrimAtPath(other)
            UsdGeom.Imageable(prim).MakeInvisible()
            old_material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
            material_path = old_material.GetPath().ReplaceName("bedAgainstFingerHousing" + str(geom))
            if not stage.GetPrimAtPath(material_path):
                if not Sdf.CopySpec(stage.GetRootLayer(), old_material.GetPath(), stage.GetRootLayer(), material_path):
                    raise RuntimeError(f"Could not copy material {old_material.GetPath()}")
            material = UsdShade.Material.Get(stage, material_path)
            if name == "bolt::bolt_shank":
                law = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
                law.CreateCompliantContactAccelerationSpringAttr(True)
                law.CreateCompliantContactStiffnessAttr(float(stiffness))
                law.CreateCompliantContactDampingAttr(float(damping))
                law.CreateRestitutionCombineModeAttr("min")
                law.CreateDampingCombineModeAttr("min")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            for rel in groups:
                if path in rel.GetTargets():
                    rel.AddTarget(other)
            author.shape_ids[str(other)] = geom
            routed[str(path)] = str(other)
            alternates.append(str(other))
        author.shape_parts[geom] = (*originals, *alternates)
        report[name] = dict(originals=originals, routed=alternates,
                            source_response=name == "bolt::bolt_shank",
                            stiffness_s2=float(stiffness), damping_s1=float(damping))
    others = set(author.shape_ids) - peers
    for original, alternate in routed.items():
        _add_permanent_vetoes(author, original, peers)
        _add_permanent_vetoes(author, alternate, others - {alternate})
    return dict(housings=identities, surfaces=report)
