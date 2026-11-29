"""Observe raw PhysX contact wrenches at their original world-space application points."""

from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


class ContactWrenchStream:
    """Read the last completed solver step, optionally writing every step to gzip JSONL.

    With the stream open, `latest` is None until the first step or after reset. A
    caller can pass a fixed world-space moment origin in metres. Both normal
    contact impulses and patch friction anchors act on actor A. The opposite
    reaction acts on actor B. Each SDK header is counted once. Joint drives,
    virtual angular-friction couples, weld forces and gravity are separate loads.
    """

    def __init__(self, task, path=None, reference_world_m=(0.0, 0.0, 0.0)):
        self.engine = getattr(task, "engine", task)
        self.path = None if path is None else Path(path)
        self.origin = np.array(reference_world_m, dtype=float)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("Expected a finite three-dimensional moment origin in world metres")
        self.headers = []
        self.latest = None
        self.epoch = 0
        self.active = False
        self.file = None
        self.subscription = None
        self.paths = {}

    def __enter__(self):
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdUtils

        if getattr(self.engine, "contact_wrench_stream", None) is not None:
            raise RuntimeError("One contact wrench stream may observe a task at a time")
        self.reset()
        self.epoch = 0
        self.paths.clear()
        self.stage_id = UsdUtils.StageCache.Get().GetId(self.engine.stage).ToLongInt()
        self.subscription = get_physx_simulation_interface().subscribe_full_contact_report_events(self._report)
        try:
            if self.path is not None:
                self.file = gzip.open(self.path, "xt", encoding="utf-8", compresslevel=1)
                self._write(
                    dict(
                        schema="roboarc.physx-contact-wrenches.v1",
                        dt_s=float(self.engine.sub_dt),
                        reference_world_m=self.origin.tolist(),
                        impulse_on="actor_a",
                        sample="end_of_public_solver_substep",
                        frame="world",
                        components=["normal_contact_impulses", "patch_friction_anchors"],
                    )
                )
            self.engine.contact_wrench_stream = self
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if getattr(self.engine, "contact_wrench_stream", None) is self:
            self.engine.contact_wrench_stream = None
        self.subscription = None
        if self.file is not None:
            self.file.close()
            self.file = None

    def __exit__(self, *_):
        self.close()

    def reset(self):
        if self.latest is not None:
            self.epoch += 1
        self.latest = None
        self.headers.clear()
        self.active = False

    def begin(self):
        self.headers.clear()
        self.active = True

    def _path(self, handle):
        from pxr import PhysicsSchemaTools

        if handle not in self.paths:
            self.paths[handle] = str(PhysicsSchemaTools.intToSdfPath(handle))
        return self.paths[handle]

    def _report(self, headers, contacts, friction):
        if not self.active:
            return
        for header in headers:
            if header.stage_id != self.stage_id or not (header.num_contact_data or header.num_friction_anchors_data):
                continue
            normals = []
            for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                point = contacts[index]
                normal = list(point.normal)
                impulse = point.impulse
                impulse = [x * float(impulse) for x in normal] if np.isscalar(impulse) else list(impulse)
                normals.append(dict(position_m=list(point.position), normal=normal, impulse_ns=impulse))
            anchors = []
            for index in range(
                header.friction_anchors_offset, header.friction_anchors_offset + header.num_friction_anchors_data
            ):
                anchor = friction[index]
                anchors.append(dict(position_m=list(anchor.position), impulse_ns=list(anchor.impulse)))
            self.headers.append(
                dict(
                    actor_a=self._path(header.actor0),
                    actor_b=self._path(header.actor1),
                    shape_a=self._path(header.collider0),
                    shape_b=self._path(header.collider1),
                    normal_contacts=normals,
                    patch_friction_anchors=anchors,
                )
            )

    def _write(self, row):
        self.file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def finish(self, substep, time_s):
        self.active = False
        bodies = defaultdict(lambda: np.zeros((2, 3)))
        for header in self.headers:
            impulse = np.zeros(3)
            moment = np.zeros(3)
            for point in (*header["normal_contacts"], *header["patch_friction_anchors"]):
                dx, dy, dz = np.asarray(point["position_m"]) - self.origin
                x, y, z = point["impulse_ns"]
                impulse += (x, y, z)
                moment += (dy * z - dz * y, dz * x - dx * z, dx * y - dy * x)
            body_a, body_b = header["actor_a"], header["actor_b"]
            if body_a != body_b:
                bodies[body_a] += (impulse, moment)
                bodies[body_b] -= (impulse, moment)
        dt = self.engine.sub_dt
        wrenches = {
            path: dict(
                impulse_ns=j.tolist(),
                angular_impulse_nms=h.tolist(),
                mean_force_n=(j / dt).tolist(),
                mean_torque_nm=(h / dt).tolist(),
            )
            for path, (j, h) in bodies.items()
        }
        self.latest = dict(
            epoch=self.epoch,
            solver_substep=int(substep),
            sim_time_s=float(time_s),
            reference_world_m=self.origin.tolist(),
            contacts=self.headers.copy(),
            bodies=wrenches,
        )
        if self.file is not None:
            self._write(self.latest)
