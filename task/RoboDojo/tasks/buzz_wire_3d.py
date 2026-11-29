"""RoboARC's frozen 3D buzz-wire task in native Isaac Sim 6.2 PhysX.

The class loads through RoboDojo's normal task registry. It owns its source
Franka-Robotiq articulation and explicit 40 Hz joint-step protocol.
"""

import os
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from task.RoboDojo.buzz_wire.spec import load_spec


class buzz_wire_3d:
    def __init__(self, instance_dir, roboarc_root, app):
        from isaacsim.core.api import World
        from isaacsim.core.experimental.utils.stage import create_new_stage
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from pxr import UsdUtils

        from task.RoboDojo.buzz_wire.grasp import add_weld_load_cell
        from task.RoboDojo.buzz_wire.robot import build_robot
        from task.RoboDojo.buzz_wire.scene import author_scene

        self.spec, self.grader, self.instance, xml, scene_dir = load_spec(instance_dir, roboarc_root)
        self.max_steps = int(os.environ.get("RCB_MAX_STEPS", "200000"))
        self.app = app
        create_new_stage()
        self.sub_dt = self.spec["physics_dt"] / self.spec["solver_substeps"]
        self.sim = World(
            stage_units_in_meters=1, physics_dt=self.sub_dt, rendering_dt=self.spec["control_dt"], device="cpu"
        )
        self.stage = self.sim.stage
        self._stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        # The source has millimetre-scale pads and metal. Keep separate
        # friction patches across the 9.8 mm handle and at real surface gaps.
        physics = self.sim.get_physics_context()
        physics.set_friction_correlation_distance(0.0005)
        physics.set_friction_offset_threshold(0.0001)
        self.spec["physx_friction_correlation_distance_m"] = physics.get_friction_correlation_distance()
        self.spec["physx_friction_offset_threshold_m"] = physics.get_friction_offset_threshold()
        self.visual_directory = tempfile.TemporaryDirectory(prefix="robodojo-buzz-visuals-")
        self.roles = author_scene(self.stage, xml, scene_dir, self.grader, self.visual_directory.name)
        self.robot = build_robot(self.stage, instance_dir, roboarc_root)
        self.load_cell_path = add_weld_load_cell(self.stage, self.robot)
        weld = xml.find("equality/weld")
        self.weld_solref = np.fromstring(weld.get("solref"), sep=" ")
        self.weld_solimp = np.fromstring(weld.get("solimp"), sep=" ")
        self.spec["grasp_constraint"] = dict(
            type="PhysX_D6_acceleration_drive",
            mujoco_solref=self.weld_solref.tolist(),
            mujoco_solimp=self.weld_solimp.tolist(),
            hand_anchor="source_hand_origin",
        )
        self.roles.update(self.robot.roles)
        self.jaw_paths = self.robot.jaw_paths
        self.spec.update(jaw_paths=self.jaw_paths, tactile_mounts=self.robot.tactile_mounts())
        self.spec["cameras"]["wrist"]["parent_path"] = self.robot.hand_path
        self.phys_dt = self.spec["physics_dt"]
        self.decimation = int(self.instance["simulator"]["control_decimation"])
        self._wand_bounds(xml)
        self.mass = float(xml.find("worldbody/body[@name='wand::wand']/inertial").get("mass"))
        self.sub_count = 0
        self.contact_observer = None
        self.events = []
        self.unknown = set()
        self._observed_substeps = 0
        self._step_subscription = get_physx_interface().subscribe_physics_on_step_events(self._physical_step, False, 0)
        self._subscription = get_physx_simulation_interface().subscribe_full_contact_report_events(self._on_contacts)
        self.sim.reset()
        self.indices = np.array([0], np.int32)
        self.reset()

    def _wand_bounds(self, xml):
        from task.RoboDojo.buzz_wire.scene import numbers

        centers, halfs, rotations = [], [], []
        for g in xml.find("worldbody/body[@name='wand::wand']").findall("geom"):
            size = numbers(g, "size", "")
            if g.get("type") == "capsule":
                half = [size[0], size[0], size[0] + size[1]]
            elif g.get("type") == "box":
                half = size
            else:
                raise ValueError(f"Unsupported wand collider {g.get('type')}")
            centers.append(numbers(g, "pos", "0 0 0"))
            rotations.append(np.roll(numbers(g, "quat", "1 0 0 0"), -1))
            halfs.append(half)
        self.centers, self.halfs, self.rotations = np.array(centers), np.array(halfs), Rotation.from_quat(rotations)

    def _physical_step(self, dt):
        if np.isclose(dt, self.sub_dt, rtol=1e-6, atol=1e-10):
            self._observed_substeps += 1

    def _on_contacts(self, headers, data, friction):
        from pxr import PhysicsSchemaTools

        for hdr in headers:
            if hdr.stage_id != self._stage_id or hdr.num_contact_data == 0:
                continue
            raw_a, raw_b = (str(PhysicsSchemaTools.intToSdfPath(id_)) for id_ in (hdr.collider0, hdr.collider1))
            aliases = getattr(self.robot, "pad_pair_aliases", {})
            a, b = aliases.get(raw_a, raw_a), aliases.get(raw_b, raw_b)
            for path in (a, b):
                if path not in self.roles:
                    self.unknown.add(path)
            # PhysX reports tangential impulses at patch anchors independently
            # of the normal contact points. Store each anchor once per pair.
            anchors = [
                dict(position_m=list(friction[index].position), impulse_ns=list(friction[index].impulse))
                for index in range(
                    hdr.friction_anchors_offset, hdr.friction_anchors_offset + hdr.num_friction_anchors_data
                )
            ]
            first = len(self.events)
            for index in range(hdr.contact_data_offset, hdr.contact_data_offset + hdr.num_contact_data):
                c = data[index]
                impulse = np.asarray(c.impulse, dtype=float)
                if impulse.ndim == 0:
                    impulse = impulse * np.array(c.normal)
                self.events.append(
                    dict(
                        role_a=self.roles.get(a, "unknown"),
                        role_b=self.roles.get(b, "unknown"),
                        shape_a=a,
                        shape_b=b,
                        **({"physx_shape_a": raw_a} if raw_a != a else {}),
                        **({"physx_shape_b": raw_b} if raw_b != b else {}),
                        position_m=list(c.position),
                        normal=list(c.normal),
                        separation_m=float(c.separation),
                        touching=bool(c.separation <= 0.0),
                        impulse_ns=impulse.tolist(),
                        force_n=(impulse / self.sub_dt).tolist(),
                        substep=self.sub_count,
                        **({"patch_friction_anchors": anchors} if anchors and index == hdr.contact_data_offset else {}),
                    )
                )

            if anchors:
                # PhysX computes tangential friction at patch anchors. Assign
                # each anchor once to its closest normal point for per-contact
                # wrench telemetry and the source forcing diagnostic. Original
                # solver normal impulses and patch anchors remain accessible.
                points = self.events[first:]
                positions = np.asarray([point["position_m"] for point in points])
                for anchor in anchors:
                    squared = np.sum((positions - anchor["position_m"]) ** 2, axis=1)
                    point = points[int(np.argmin(squared))]
                    point["force_n"] = (
                        np.asarray(point["force_n"]) + np.asarray(anchor["impulse_ns"]) / self.sub_dt
                    ).tolist()

    def wand_state(self):
        pose, vel = self.wand.get_transforms()[0].astype(float), self.wand.get_velocities()[0].astype(float)
        # PhysX provides velocity at the mass center; RoboARC grades velocity
        # at the named body's origin in the world frame.
        offset_world = Rotation.from_quat(pose[3:]).apply(self.wand_com_local)
        velocity_at_origin = vel[:3] - np.cross(vel[3:], offset_world)
        return pose[:3], np.roll(pose[3:], 1), velocity_at_origin, vel[3:]

    def wand_com_velocity(self):
        return self.wand.get_velocities()[0, :3].astype(float)

    def weld_wrench(self):
        return self.robot.view.get_link_incoming_joint_force()[0, self.load_cell_index].astype(float)

    def _state(self, contacts, coverage):
        p, q, v, w = self.wand_state()
        rotation = Rotation.from_quat(np.roll(q, -1))
        centers = p + rotation.apply(self.centers)
        extent = np.einsum("nij,nj->ni", abs((rotation * self.rotations).as_matrix()), self.halfs)
        rmin, rmax = self.robot.collision_aabbs()
        state = dict(
            physics_step=self.tick,
            bodies={"wand": dict(position_m=p, quaternion_wxyz=q, linear_velocity_m_s=v, angular_velocity_rad_s=w)},
            assist_active=self.grasp_active,
            contact_events=dict(
                schema_version=1,
                physics_step=self.tick,
                substeps_complete=coverage,
                geometry_roles_complete=not self.unknown,
                events=contacts,
            ),
            release_geometry=dict(
                schema_version=1,
                physics_step=self.tick,
                complete=not self.unknown,
                robot_present=True,
                robot_bounds_m=np.stack([rmin, rmax], axis=1),
                target_bounds_m={"wand": np.stack([centers - extent, centers + extent], axis=1)},
            ),
        )
        return state

    def _initialize_actors(self):
        self.robot.initialize()
        self.wand = self.robot.simview.create_rigid_body_view("/World/Wand")
        self.hand_view = self.robot.simview.create_rigid_body_view(self.load_cell_path)
        self.load_cell_index = self.robot.view.shared_metatype.link_names.index(self.load_cell_path.split("/")[-1])
        if self.wand.count != 1 or self.hand_view.count != 1:
            raise RuntimeError("Incomplete frozen scene binding")
        self.wand_com_local = self.wand.get_coms()[0, :3].astype(float)
        p = np.asarray(self.spec["start_pose_wxyz"])
        self.wand.set_transforms(np.r_[p[:3], np.roll(p[3:], -1)][None, :].astype("f"), self.indices)
        self.wand.set_velocities(np.zeros((1, 6), "f"), self.indices)

    def reset(self):
        from omni.physx import get_physx_interface
        from task.RoboDojo.buzz_wire.grasp import GraspBackend
        from task.RoboDojo.buzz_wire.safety import Safety

        weld = getattr(self, "grasp", None)
        if weld and self.stage.GetPrimAtPath(weld.weld_path).IsValid():
            weld.release(None)
        if getattr(self, "control_step", 0):
            # Publish the birth configuration before rebuilding the solver so the old
            # contact manifold and grasp constraint cannot seed the next episode.
            self._initialize_actors()
            self.robot.simview.update_articulations_kinematic()
            get_physx_interface().update_transformations(False, True, True, False)
            self.sim.reset()
        self.robot.safety_events.clear()
        self._initialize_actors()
        # Stage readers, including wrist-mounted cameras, must see the same
        # birth pose as the physics tensors when reset returns.
        self.robot.simview.update_articulations_kinematic()
        get_physx_interface().update_transformations(True, True)
        self.action = np.array(self.spec["home_action"])
        if stream := getattr(self, "contact_wrench_stream", None):
            stream.reset()
        self.tick = self.control_step = self.sub_count = 0
        self.events = []
        self.last_contacts = []
        self.unknown.clear()
        self.safety = Safety()
        self.grasp = GraspBackend(self, self.instance["simulator"]["grasp_assist"])
        self.grader.initialize(self._state([], True))
        return self.observe()

    @property
    def grasp_active(self):
        return self.grasp.manager.hands["arm"]["binding"] is not None

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if len(a) != self.instance["action_dim"]:
            raise ValueError(f"action must have {self.instance['action_dim']} entries, got {len(a)}")
        if not np.isfinite(a).all():
            raise ValueError("action contains nan/inf")
        if self.control_step >= self.max_steps:
            raise RuntimeError(f"{self.max_steps} control steps reached (runaway guard); call reset()")
        if self.grader.result.terminated:
            return self.observe()
        static_stop = self.safety.static_stop(self.grasp.last_rows, self.control_step + 1)
        self.robot.set_action(a, static_stop=static_stop)
        self.action = self.robot._last_action.copy()
        self.last_contacts = []
        self.control_step += 1
        for _ in range(self.decimation):
            self.tick += 1
            self.grasp.manager.before_tick(self.tick)
            observed_before = self._observed_substeps
            contacts = []
            for substep in range(self.spec["solver_substeps"]):
                self.sub_count += 1
                self.events = []
                if substep + 1 == self.spec["solver_substeps"]:
                    # The release retains the torque entering the last solved substep.
                    # A touch can end the episode after any benchmark tick.
                    self.robot.sample_motor_efforts()
                stream = getattr(self, "contact_wrench_stream", None)
                if stream is not None:
                    stream.begin()
                self.sim.step(render=False)
                if stream is not None:
                    stream.finish(self.sub_count, self.sub_count * self.sub_dt)
                self.grasp.sample(self.events)
                if self.contact_observer is not None:
                    self.contact_observer(self.events)
                contacts.extend(self.events)
            self.grasp.manager.after_tick(self.phys_dt)
            drive = self.robot.meta["robot"]["actuators"][:7]
            q = self.robot.positions()[:7]
            v = self.robot.velocities()[:7]
            kp, kd = ([a[k] for a in drive] for k in ("kp", "kv"))
            tau = kp * (self.action[:7] - q) - kd * v
            ratio = float(min(1.0, np.max(abs(tau) / self.robot.torque_caps)))
            self.safety.tick(self.events, self.grasp_active, self.jaw_paths, ratio, self.phys_dt)
            self.last_contacts.extend(contacts)
            result = self.grader.update(
                self._state(contacts, self._observed_substeps - observed_before == self.spec["solver_substeps"]),
                self.phys_dt,
            )
            if result.terminated:
                break
        return self.observe()

    def observe(self):
        p, q, v, w = self.wand_state()
        tcp, rot = self.robot.tcp_pose()
        res = self.grader.result
        motor = self.robot.efforts(individual=True)
        return dict(
            step=self.control_step,
            sim_time=self.tick * self.phys_dt,
            physics_step=self.tick,
            solver_substep=self.sub_count,
            status=("success" if res.task_success else "failure" if res.terminated else "running"),
            failure=(res.reason if res.terminated and not res.task_success else None),
            grade=bool(res.task_success),
            metrics=res.metrics,
            joint_positions=self.robot.positions().tolist(),
            joint_velocities=self.robot.velocities().tolist(),
            joint_efforts=np.r_[motor[:7], motor[7:].sum()].tolist(),
            finger_motor_efforts=motor[7:].tolist(),
            projected_joint_reactions=self.robot.projected_reactions().tolist(),
            tcp_pose_wxyz=np.r_[tcp, rot].tolist(),
            wand_pose_wxyz=np.r_[p, q].tolist(),
            wand_velocity=np.r_[v, w].tolist(),
            wand_com_velocity_world_m_s=self.wand_com_velocity().tolist(),
            grasp_active=self.grasp_active,
            safety=self.safety.describe(),
            joint_effort_kind="source_motor_law_reconstructed_before_last_physx_substep_or_at_reset",
            contact_force_kind="PhysX_normal_plus_friction_at_nearest_contact_point",
            grasp_rejection=self.grasp.manager.hands["arm"]["rejection"],
            applied_target_guards=getattr(self.robot, "safety_events", {}),
            weld_load_method="PhysX_incoming_joint_wrench_of_collision_free_link",
            weld_wrench_child_frame=self.weld_wrench().tolist(),
            weld_balance_force_n=self.grasp.balance_force_n if self.grasp_active else None,
            weld_mean_force_n=self.grasp.mean_force_n if self.grasp_active else None,
            grasp_phase=self.grasp.manager.hands["arm"]["phase"],
            action=self.action.tolist(),
        )

    def ik(self, pos, quat_wxyz, seed=None):
        return self.robot.ik(pos, quat_wxyz, seed).tolist()

    def describe(self):
        return self.spec

    def render(self):
        from isaacsim.core.rendering_manager import RenderingManager

        RenderingManager.render()

    def close(self):
        self._subscription = self._step_subscription = None
        self.sim.stop()
        self.sim.clear_instance()
        self.visual_directory.cleanup()
