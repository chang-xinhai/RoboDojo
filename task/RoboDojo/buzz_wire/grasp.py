"""PhysX contact-weld backend for RoboARC's original grasp state machine."""

from collections import deque

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

LOAD_CELL = "/World/Robot/weld_load_cell"


def add_weld_load_cell(stage, robot):
    # The only external joint on this collision-free 1 mg link is the wand
    # weld. Its incoming articulation wrench isolates the actual solver load.
    body = UsdGeom.Xform.Define(stage, LOAD_CELL)
    hand = UsdGeom.Xformable(stage.GetPrimAtPath(robot.hand_path))
    body.AddTransformOp().Set(hand.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
    rb.CreateDisableGravityAttr(True)
    rb.CreateAngularDampingAttr(0.0)
    rb.CreateLinearDampingAttr(0.0)
    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(1e-6)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-9))
    joint = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/joints/weld_transducer")
    joint.CreateBody0Rel().SetTargets([robot.grasp_body_path])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*robot.hand_local_pos))
    joint.CreateLocalRot0Attr(Gf.Quatf(*np.roll(robot.hand_local_rot.as_quat(), 1)))
    joint.CreateBody1Rel().SetTargets([LOAD_CELL])
    return LOAD_CELL


class GraspBackend:
    hands = {"arm": None}
    weld_path = "/World/ContactWeld"

    def __init__(self, env, cfg):
        from topogym.utils.grasp import GraspAssistConfig, GraspTarget
        from topogym.world.mujoco.grasp import WELD_CONTACT_LOST_S, WELD_SLIP_FORCE_N, WELD_SLIP_WINDOW_S
        from topogym.world.physics.grasp_manager import GraspManager

        targets = [GraspTarget(**{**d, "center_m": tuple(d["center_m"])}) for d in cfg["targets"]]
        self.config = GraspAssistConfig(**{**cfg, "targets": tuple(targets)})
        self.env = env
        robot_id = env.instance["simulator"]["robot_id"]
        self.slip_force = WELD_SLIP_FORCE_N[robot_id]
        self.slip_samples = max(1, round(WELD_SLIP_WINDOW_S / env.sub_dt))
        self.contact_lost_s = WELD_CONTACT_LOST_S[robot_id]
        self.manager = GraspManager(self, self.config)
        self.last_rows = []
        self.mean_force_n = 0.0
        self.balance_force_n = 0.0

    def fraction(self, hand):
        return self.env.action[-1] / 0.8

    def finger_fractions(self):
        robot = self.env.robot
        return robot.view.get_dof_positions()[0, robot.dofs[-2:]].astype(float) / 0.8

    def candidates(self, hand):
        pos, quat = self.env.wand_state()[:2]
        center = pos + Rotation.from_quat(np.roll(quat, -1)).apply(self.config.targets[0].center_m)
        if np.linalg.norm(center - self.env.robot.tcp_pose()[0]) > self.config.max_tcp_distance_m:
            return []
        sides = set()
        for row in self.last_rows:
            if not row["touching"] or -row["separation_m"] > self.config.max_penetration_m:
                continue
            if np.linalg.norm(np.asarray(row["position_m"]) - center) > self.config.targets[0].radius_m:
                continue
            if not any(r.startswith("wand_") for r in (row["role_a"], row["role_b"])):
                continue
            for side, jaw in self.env.jaw_paths.items():
                if any(path.startswith(jaw + "/") for path in (row["shape_a"], row["shape_b"])):
                    sides.add(side)
        return [("wand", "wand")] if sides == set(self.env.jaw_paths) else []

    def relative_pose(self):
        from topogym.utils.grasp import relative_pose

        body = self.env.hand_view.get_transforms()[0]
        return relative_pose(body[:3], np.roll(body[3:], 1), *self.env.wand_state()[:2])

    def acquire(self, hand, key):
        rel = self.relative_pose()
        joint = UsdPhysics.Joint.Define(self.env.stage, self.weld_path)
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateBody0Rel().SetTargets([self.env.load_cell_path])
        joint.CreateBody1Rel().SetTargets(["/World/Wand"])
        # The frozen MuJoCo weld anchors at the hand origin expressed in
        # the wand frame. Its solref specifies response time and damping.
        rotation = Rotation.from_quat(np.roll(rel["quaternion_wxyz"], -1)).inv()
        joint.CreateLocalPos1Attr(Gf.Vec3f(*rotation.apply(-np.asarray(rel["position_m"]))))
        joint.CreateLocalRot1Attr(Gf.Quatf(*np.roll(rotation.as_quat(), 1)))
        joint.CreateCollisionEnabledAttr(True)
        tau, ratio = self.env.weld_solref
        # At equilibrium, the source constraint admits (1-d) of the free
        # acceleration against d of the correcting acceleration. The PhysX
        # drive sees the whole external acceleration. Map the near-zero
        # impedance into steady compliance, keeping critical damping.
        impedance = self.env.weld_solimp[0]
        inverse_compliance = impedance / (1.0 - impedance)
        for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
            drive.CreateTypeAttr("acceleration")
            # PhysX acceleration drives use SI gains (1/s², 1/s).
            # USD angular drive coefficients are expressed per degree.
            units = np.pi / 180.0 if axis.startswith("rot") else 1.0
            drive.CreateStiffnessAttr(float(units * inverse_compliance / (tau * ratio) ** 2))
            drive.CreateDampingAttr(float(units * np.sqrt(inverse_compliance) * 2.0 / tau))
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateTargetVelocityAttr(0.0)
        self.force_window = deque(maxlen=self.slip_samples)
        self.untouched = 0.0
        self.slipped = False
        self.mean_force_n = 0.0
        self.balance_force_n = 0.0
        self.prev_v = self.env.wand_com_velocity().copy()
        return dict(target=list(key), relative_pose=rel, finger_fractions=self.finger_fractions().tolist())

    def release(self, binding):
        self.env.stage.RemovePrim(self.weld_path)

    def exists(self, binding):
        return self.env.stage.GetPrimAtPath(self.weld_path).IsValid()

    def sample(self, rows):
        self.last_rows = rows
        if self.manager.hands["arm"]["binding"] is None:
            return
        dt = self.env.sub_dt
        # Newton's law at the wand COM gives the translational joint reaction from
        # measured velocity, gravity and the other impulses acting on this rigid body.
        v = self.env.wand_com_velocity()
        impulse = np.zeros(3)
        touched = False
        for row in rows:
            if row["role_a"].startswith("wand_"):
                sign, other = 1, row["shape_b"]
            elif row["role_b"].startswith("wand_"):
                sign, other = -1, row["shape_a"]
            else:
                continue
            impulse += sign * np.array(row["impulse_ns"])
            for anchor in row.get("patch_friction_anchors", ()):
                impulse += sign * np.array(anchor["impulse_ns"])
            # The released Buzz finger and wand have zero detection margin. A
            # separated, unloaded prediction cannot restart the lost-grasp timer.
            if row["touching"] or any(row["force_n"]):
                touched |= any(other.startswith(p + "/") for p in self.env.jaw_paths.values())
        self.untouched = 0.0 if touched else self.untouched + dt
        force = self.env.mass * ((v - self.prev_v) / dt - np.array([0.0, 0.0, -9.81])) - impulse / dt
        self.prev_v = v.copy()
        self.balance_force_n = float(np.linalg.norm(force))
        wrench = self.env.weld_wrench()
        self.force_window.append(float(np.linalg.norm(wrench[:3])))
        self.mean_force_n = sum(self.force_window) / self.force_window.maxlen
        self.slipped |= self.mean_force_n > self.slip_force

    def check_health(self, binding):
        from topogym.utils.grasp import relative_error

        d, a = relative_error(binding["relative_pose"], self.relative_pose())
        if d > self.config.max_translation_error_m or a > self.config.max_rotation_error_rad:
            return "relative_pose_error"
        if np.max(binding["finger_fractions"] - self.finger_fractions()) > self.config.max_finger_opening_fraction:
            return "physical_fingers_opened"
        if self.slipped:
            return "grasp_slipped"
        if self.untouched >= self.contact_lost_s - 1e-12:
            return "finger_contact_lost"
