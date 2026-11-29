"""Measure native PhysX grasp constraints at the released hand frame."""

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from .author import frame_joint, pose, rotation


def add_sensors(author):
    env = author.env
    m, d = author.m, author.neutral
    world = getattr(env, "source_world", None)
    manifest = world.manifest if world is not None else {}
    # A multi-link grasp's energy bound applies independently to every weld.
    # A sensor shared by that hand's constraints would measure only the sum.
    individual = (manifest.get("profile") or {}).get("weld_work_guard_j") is not None
    by_binding = {}
    sensors = {}
    for record in manifest.get("welds", []):
        eid = int(m.eq(record["name"]).id)
        hand = int(m.eq_obj1id[eid])
        binding = f"{hand}_{eid}" if individual else str(hand)
        if binding not in by_binding:
            owner = int(author.owner[hand])
            root = int(m.body_rootid[hand])
            path = f"/World/MJCF/r{root}/wrench_{binding}"
            body = UsdGeom.Xform.Define(author.stage, path)
            r = rotation(d.xquat[hand])
            pose(body, d.xpos[hand], r)
            prim = body.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateDisableGravityAttr(True)
            rb.CreateAngularDampingAttr(0.0)
            rb.CreateLinearDampingAttr(0.0)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(1e-6)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-9))
            joint = UsdPhysics.FixedJoint.Define(author.stage, f"/World/MJCF/r{root}/wrench_parent_{binding}")
            frame_joint(joint, author.paths[owner], *author.rel(owner, d.xpos[hand], r), 0)
            frame_joint(joint, path, np.zeros(3), Rotation.identity(), 1)
            by_binding[binding] = (path, root)
        sensors[eid] = (hand, *by_binding[binding])
    return sensors


def weld(stage, path, solref, solimp):
    joint = UsdPhysics.Joint.Define(stage, path)
    tau, ratio = map(float, solref)
    d = float(solimp[0])
    inv_compliance = d / max(1 - d, 1e-8)
    for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
        drive.CreateTypeAttr("acceleration")
        units = np.pi / 180 if axis.startswith("rot") else 1.0
        drive.CreateStiffnessAttr(units * inv_compliance / (tau * ratio) ** 2)
        drive.CreateDampingAttr(units * 2 * np.sqrt(inv_compliance) / tau)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTargetVelocityAttr(0.0)
    return joint
