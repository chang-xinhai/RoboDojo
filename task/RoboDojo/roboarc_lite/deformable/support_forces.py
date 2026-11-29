"""Resolve the force transmitted from a contact-free PhysX load cell onto a rope segment."""
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation


class SupportForces:
    def __init__(self, env, body_ids):
        nodes = {int(body): i for i, body in enumerate(body_ids)}
        sensors = env.author.sensors
        paths = {path for eid, (_, path, _) in sensors.items() if int(env.model.eq_obj2id[eid]) in nodes}
        # Track all welds that can share one of these cells. The combined reading
        # only identifies the local support if every active weld loads the same node.
        self.bindings = {}
        for eid, (_, path, _) in sensors.items():
            if path in paths and eid in env._sensor_indices:
                node = nodes.get(int(env.model.eq_obj2id[eid]))
                self.bindings[eid] = (path, node, *env._sensor_indices[eid])
        self.eids = np.array(list(self.bindings), dtype=int)
        self.view = env.simview.create_rigid_body_view(sorted(paths)) if paths else None
        if self.view is not None:
            self.slots = {path: i for i, path in enumerate(self.view.prim_paths)}
            self.mass = self.view.get_masses().ravel().copy()
        self.active = []
        self.previous_velocity = None

    def start(self, env, needs_measurement):
        self.active = []
        if not needs_measurement:
            return
        sharing = defaultdict(list)
        for eid in self.eids[env.data.eq_active[self.eids].astype(bool)]:
            path, node, view, link = self.bindings[int(eid)]
            sharing[path].append((int(eid), node, view, link))
        for path, welds in sharing.items():
            eid, node, view, link = welds[0]
            if node is not None and all(row[1] == node for row in welds):
                self.active.append((self.slots[path], node, view, link, [row[0] for row in welds]))
        if self.active:
            self.previous_velocity = self.view.get_velocities()[:, :3].copy()

    def sample(self, env):
        transforms = self.view.get_transforms()
        velocity = self.view.get_velocities()[:, :3]
        reactions = {}
        readings = []
        for slot, node, view, link, welds in self.active:
            if view not in reactions:
                reactions[view] = view.get_link_incoming_joint_force()[0]
            parent_force = Rotation.from_quat(transforms[slot, 3:]).apply(reactions[view][link, :3])
            # The collision-free sensor has gravity disabled and its linear
            # velocity tensor is measured at its COM. The remainder of its
            # incoming joint load acts on the other side of the grasp.
            acceleration = (velocity[slot] - self.previous_velocity[slot]) / env.sub_dt
            force = parent_force - self.mass[slot] * acceleration
            if np.all(np.isfinite(force)):
                readings.append((node, force, welds))
        return readings
