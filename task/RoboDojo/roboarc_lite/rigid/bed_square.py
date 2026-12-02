"""Physical response of the released square-driver bed bolt."""

import mujoco
import numpy as np
from pxr import PhysxSchema

from ..core.joint_friction import JointFrictionDrive
from .bed_contact import route_housing_contacts


class BedSquare:
    def author(self, env):
        model, author = env.model, env.author
        equality = int(model.eq("bolt::thread_lead").id)
        slide, spin = map(int, (model.eq_obj1id[equality], model.eq_obj2id[equality]))
        if (model.eq_type[equality] != mujoco.mjtEq.mjEQ_JOINT
                or model.joint(slide).name != "bolt::thr_s"
                or model.joint(spin).name != "bolt::thr_h"
                or not model.eq_active0[equality]
                or model.body_rootid[model.jnt_bodyid[slide]] != model.body_rootid[model.jnt_bodyid[spin]]):
            raise ValueError("Expected the source square-bolt slide and spindle on one articulation")
        if (model.jnt_type[slide] != mujoco.mjtJoint.mjJNT_SLIDE
                or model.jnt_type[spin] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("The source thread must couple a prismatic axis to a revolute axis")

        offset, pitch = model.eq_data[equality, :2]
        impedance = model.eq_solimp[equality, 0]
        if np.any(model.eq_data[equality, 2:5]) or model.eq_solimp[equality, 1] != impedance:
            raise ValueError("Expected a linear source lead with constant impedance")
        tau, ratio = model.eq_solref[equality]
        stiffness = 1 / (tau * impedance * ratio)**2
        damping = 2 / (tau * impedance)
        frequency = np.sqrt(impedance**2 * stiffness / (1 - impedance))
        step_damping = impedance * damping / (1 - impedance) - model.opt.timestep * frequency**2

        # The source equality acts on coordinates relative to qpos0:
        # slide [m] - pitch [m/rad] * spindle [rad] - offset [m] = 0.
        # PhysX's USD parser names the one free axis rotX for either joint kind
        # and interprets the revolute attribute in degrees.
        self.mimic = PhysxSchema.PhysxMimicJointAPI.Apply(author.joints[slide].GetPrim(), "rotX")
        self.mimic.CreateReferenceJointRel().SetTargets([author.joints[spin].GetPath()])
        self.mimic.CreateReferenceJointAxisAttr("rotX")
        self.mimic.CreateGearingAttr(float(-pitch * np.pi / 180))
        self.mimic.CreateOffsetAttr(float(-offset))
        self.mimic.CreateNaturalFrequencyAttr(float(frequency))
        self.mimic.CreateDampingRatioAttr(float(step_damping / (2 * frequency)))
        author.mimics.add(equality)
        self.thread = dict(slide=slide, spin=spin, pitch=float(pitch), offset=float(offset),
                           slide_rest_m=float(model.qpos0[model.jnt_qposadr[slide]]),
                           spindle_rest_rad=float(model.qpos0[model.jnt_qposadr[spin]]),
                           slide_axis=model.jnt_axis[slide].tolist(), spindle_axis=model.jnt_axis[spin].tolist())

    def bind_helical_reaction(self, env):
        return HelicalReaction(env, self.thread)

    def finalize_contact_shapes(self, env):
        self.housing_routes = route_housing_contacts(env)

    def initialize(self, env):
        self.friction = JointFrictionDrive.passive_axis(env, "bolt::thr_h")
        if env.mechanism is not None:
            env.mechanism.helical_reaction.before_substep()

    def before_substep(self, env):
        # The source solver settles the home state after the first initialize.
        if hasattr(self, "friction"):
            self.friction.update()

    def describe(self, env, description):
        description["bed_square_threads"] = {
            **self.thread,
            "usd_driven_joint": str(self.mimic.GetPath()),
            "usd_reference_joint": str(self.mimic.GetReferenceJointRel().GetTargets()[0]),
            "usd_gearing_m_per_degree": self.mimic.GetGearingAttr().Get(),
            "usd_natural_frequency_rad_s": self.mimic.GetNaturalFrequencyAttr().Get(),
            "usd_damping_ratio": self.mimic.GetDampingRatioAttr().Get(),
        }
        description["bed_square_housing_routes"] = self.housing_routes
        description["passive_spindle_friction"] = self.friction.readback()
        return description


class HelicalReaction:
    """Read the source-axis reaction from the live coupled articulation."""

    def __init__(self, env, thread):
        self.env = env
        model = env.model
        self.joints = (thread["slide"], thread["spin"])
        self.dofs = model.jnt_dofadr[list(self.joints)]
        self.pitch = thread["pitch"]
        self.previous_velocity = env.data.qvel[self.dofs].copy()

    def before_substep(self):
        self.previous_velocity[:] = self.env.data.qvel[self.dofs]

    def torque(self, data):
        model = self.env.model
        velocity = data.qvel[self.dofs]
        acceleration = (velocity - self.previous_velocity) / self.env.sub_dt
        # An episode reset replaces the PhysX articulation views.
        views = [self.env._joint_view[joint] for joint in self.joints]
        force = np.array([view.get_dof_projected_joint_forces()[0, slot] for view, slot in views])
        force += model.dof_armature[self.dofs] * acceleration + model.dof_damping[self.dofs] * velocity
        # Virtual work along the helical coordinate gives N*m.
        return float(force[1] + self.pitch * force[0])
