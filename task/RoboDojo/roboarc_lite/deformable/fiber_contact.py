"""Fixed-force contact response measured on the released Fiber 09 2F85 pads against the sheath."""
from pxr import PhysxSchema, UsdPhysics, UsdShade

PAD_STIFFNESS_N_M = 183863.87251286136
PAD_DAMPING_NS_M = 1702.7795135525719


def apply_fiber_pad_response(env):
    model = env.model
    for side in ("left", "right"):
        for number in (1, 2):
            name = f"r85_{side}_pad{number}"
            gid = model.geom(name).id
            material = UsdShade.Material.Define(env.stage, f"/World/MJCF/materials/fiber_pad_{name}")
            surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            friction = float(model.geom_friction[gid, 0])
            surface.CreateStaticFrictionAttr(friction)
            surface.CreateDynamicFrictionAttr(friction)
            surface.CreateRestitutionAttr(0)
            response = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
            response.CreateFrictionCombineModeAttr("max")
            response.CreateCompliantContactAccelerationSpringAttr(False)
            response.CreateCompliantContactStiffnessAttr(PAD_STIFFNESS_N_M)
            response.CreateCompliantContactDampingAttr(PAD_DAMPING_NS_M)
            collider = env.stage.GetPrimAtPath(env.author.shapes[gid])
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose="physics")


def describe_fiber_contact(env):
    """Record the two live physical channels for the 2F85 drive and joint drag."""
    channels = {}
    for name in ("finger_joint1", "finger_joint2"):
        joint_id = env.model.joint(name).id
        view, index = env._joint_view[joint_id]
        channels[name] = {
            "motor_stiffness_nm_rad": float(view.get_dof_stiffnesses()[0, index]),
            "motor_damping_nms_rad": float(view.get_dof_dampings()[0, index]),
            "motor_torque_cap_nm": float(view.get_dof_max_forces()[0, index]),
            "passive_viscous_nms_rad": float(view.get_dof_friction_properties()[0, index, 2]),
        }
    return {
        "pad_normal_stiffness_n_m": PAD_STIFFNESS_N_M,
        "pad_normal_damping_ns_m": PAD_DAMPING_NS_M,
        "drives": channels,
    }
