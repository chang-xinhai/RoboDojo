"""PhysX contact response of the twelve source ALOHA finger-pad shapes."""

import numpy as np
from pxr import PhysxSchema, UsdPhysics, UsdShade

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
