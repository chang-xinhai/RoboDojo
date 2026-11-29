"""PhysX contact response of the twelve source ALOHA finger-pad shapes."""

import numpy as np
from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade

# Fit F = effective_normal_mass * (k * penetration - c * separating_speed)
# to measured MuJoCo contacts from two release instances, equally weighted.
PAD_STIFFNESS_S2 = 1_287_100.0
PAD_DAMPING_S = 835.0
PAD_NAMES = {
    f"{arm}/{finger}_g{index}" for arm in ("left", "right") for finger in ("left", "right") for index in range(3)
}


def apply_pad_response(author):
    surfaces = [(g, path) for g, path in author.shapes.items() if author.m.geom(g).name in PAD_NAMES]
    if len(surfaces) != len(PAD_NAMES):
        raise ValueError("Release ALOHA model must have twelve finger pad shapes")
    materials = {}
    for g, path in surfaces:
        mu = float(author.m.geom_friction[g, 0])
        if mu not in materials:
            pad = UsdShade.Material.Define(author.stage, "/World/MJCF/materials/aloha_pad_" + str(len(materials)))
            material = UsdPhysics.MaterialAPI.Apply(pad.GetPrim())
            material.CreateStaticFrictionAttr(mu)
            material.CreateDynamicFrictionAttr(mu)
            material.CreateRestitutionAttr(0.0)
            response = PhysxSchema.PhysxMaterialAPI.Apply(pad.GetPrim())
            response.CreateFrictionCombineModeAttr("max")
            response.CreateCompliantContactAccelerationSpringAttr(True)
            response.CreateCompliantContactStiffnessAttr(PAD_STIFFNESS_S2)
            response.CreateCompliantContactDampingAttr(PAD_DAMPING_S)
            materials[mu] = pad
        UsdShade.MaterialBindingAPI.Apply(author.stage.GetPrimAtPath(path)).Bind(
            materials[mu], materialPurpose="physics"
        )


    apply_clock_arbor_response(author)


def apply_clock_arbor_response(author):
    """Map the measured normal response of the three released shaft surfaces."""
    model = author.m
    if not any(model.geom(g).name == "clock::fourth_arbor" for g in author.shapes):
        return
    reference = author.shapes[int(model.geom("left/left_g2").id)]
    source_binding = UsdShade.MaterialBindingAPI(author.stage.GetPrimAtPath(reference))
    source = PhysxSchema.PhysxMaterialAPI(source_binding.ComputeBoundMaterial("physics")[0].GetPrim())
    for wheel in ("center", "third", "fourth"):
        g = int(model.geom(f"clock::{wheel}_arbor").id)
        prim = author.stage.GetPrimAtPath(author.shapes[g])
        binding = UsdShade.MaterialBindingAPI(prim)
        original = binding.ComputeBoundMaterial("physics")[0]
        path = original.GetPath().ReplaceName("clockArborNativeSliding" + str(g))
        if not Sdf.CopySpec(author.stage.GetRootLayer(), original.GetPath(), author.stage.GetRootLayer(), path):
            raise RuntimeError(f"Could not copy the released Clock material for {wheel}")
        material = UsdShade.Material.Get(author.stage, path)
        normal = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        normal.CreateCompliantContactAccelerationSpringAttr(True)
        normal.CreateCompliantContactStiffnessAttr(source.GetCompliantContactStiffnessAttr().Get())
        normal.CreateCompliantContactDampingAttr(source.GetCompliantContactDampingAttr().Get())
        binding.Bind(material, materialPurpose="physics")


def apply_rail_response(author, equality, joint_a, joint_b, mimic):
    """Reproduce the loaded compliance of the released ALOHA slider equality."""
    m = author.m
    names = {m.joint(joint_a).name, m.joint(joint_b).name}
    is_finger_pair = any(names == {arm + "/left_finger", arm + "/right_finger"} for arm in ("left", "right"))
    if (
        is_finger_pair
        and np.allclose(m.eq_solref[equality], [0.00125, 2.0])
        and np.allclose(m.eq_solimp[equality], [0.9, 0.95, 0.001, 0.5, 2.0])
    ):
        # An independent rail fixture uses the source inverse masses, equality
        # response and 0–16 N loads; this maps its measured extension into PhysX.
        mimic.CreateNaturalFrequencyAttr(1280.0)
        mimic.CreateDampingRatioAttr(4.0)
