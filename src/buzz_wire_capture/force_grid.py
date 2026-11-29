"""Integrate the PhysX point and friction-anchor impulses on the two moving tactile surfaces."""

import numpy as np
from scipy.spatial.transform import Rotation


class PadForceGrid:
    """Mean force magnitudes per taxel, with the signed impulses preserved in the trace.

    The v2 stream projects every impulse at its native world position. The v1
    mode uses the historical nearest-point force for compatibility. Both keep
    the normal contact count separate from the number of friction anchors.
    """

    rows = 40
    cols = 24
    face_tolerance_m = 0.002

    def __init__(self, task, mounts, method="sdk_anchor_v2"):
        if method not in ("sdk_anchor_v2", "nearest_point_v1"):
            raise ValueError(f"Unknown tactile force projection {method}")
        self.method = method
        self.articulation = task.robot.view
        self.dt = float(task.sub_dt)
        self.mounts = mounts
        self.labels = {m["parent_path"]: s for s, m in mounts.items()}
        names = self.articulation.shared_metatype.link_names
        self.indices = {s: names.index(m["parent_path"].rsplit("/", 1)[-1]) for s, m in mounts.items()}
        self.impulses = {s: np.zeros((self.rows, self.cols, 2)) for s in mounts}
        self.counts = {s: np.zeros((2, self.rows, self.cols), dtype=np.uint32) for s in mounts}
        self.source_counts = {s: np.zeros(2, dtype=np.uint32) for s in mounts}
        # window[inside, channel] stores the signed impulse and its first moment about the pad centre.
        self.wrenches = {s: np.zeros((2, 2, 2, 3)) for s in mounts}
        self.last_time = 0.0

    def _project(self, side, source, channel, frame, first_pose, sign, other, role, touching):
        mount = self.mounts[side]
        translation, rotation = frame
        local = rotation.apply(np.asarray(source["position_m"]) - translation)
        diff = local - mount["center"]
        normal = np.asarray(mount["normal"])
        right = np.asarray(mount["image_right"])
        down = np.cross(normal, right)
        uv = np.array(
            [self.cols * (diff @ right / mount["width_m"] + 0.5), self.rows * (diff @ down / mount["height_m"] + 0.5)]
        )
        depth = float(diff @ normal)
        valid = bool(
            np.all(uv >= 0) and uv[0] < self.cols and uv[1] < self.rows and abs(depth) <= self.face_tolerance_m
        )
        if self.method == "sdk_anchor_v2":
            impulse = rotation.apply(np.asarray(source["impulse_ns"]) * sign)
        else:
            impulse = rotation.apply(np.asarray(source["force_n"]) * (sign * self.dt))
        normal_component = float(impulse @ normal)
        magnitudes = np.array([abs(normal_component), np.linalg.norm(impulse - normal_component * normal)])
        projection = dict(
            side=side,
            other_shape=other,
            other_role=role,
            local_position_m=local.tolist(),
            face_offset_m=depth,
            taxel_uv=uv.tolist(),
            in_pad_window=valid,
            normal_force_magnitude_n=float(magnitudes[0] / self.dt),
            tangential_force_magnitude_n=float(magnitudes[1] / self.dt),
            impulse_on_pad_local_ns=impulse.tolist(),
        )
        if channel == 0:
            projection["geometric_touch"] = bool(touching)
            projection["solver_contact_type"] = "overlap_or_touch" if touching else "contact_offset"
        if first_pose is not None:
            projection["pad_pose_world_xyz_xyzw"] = first_pose.tolist()
        source.setdefault("pad_contacts", []).append(projection)
        self.source_counts[side][channel] += 1
        wrench = self.wrenches[side][int(valid), channel]
        wrench[0] += impulse
        wrench[1] += np.cross(diff, impulse)
        if valid:
            col, row = uv.astype(int)
            self.impulses[side][row, col] += magnitudes
            self.counts[side][channel, row, col] += 1

    def sample(self, events):
        """Read the two true link transforms once after each solved physical step."""
        links = None
        frames = {}
        for event in events:
            for a, b, r, sign in (("shape_a", "shape_b", "role_b", 1), ("shape_b", "shape_a", "role_a", -1)):
                side = self.labels.get(event[a].rsplit("/", 1)[0])
                if side is None:
                    continue
                if links is None:
                    links = np.asarray(self.articulation.get_link_transforms())[0]
                first_pose = None
                if side not in frames:
                    first_pose = links[self.indices[side]]
                    frames[side] = (first_pose[:3], Rotation.from_quat(first_pose[3:]).inv())
                self._project(side, event, 0, frames[side], first_pose, sign, event[b], event[r], event["touching"])
                if self.method == "sdk_anchor_v2":
                    for anchor in event.get("patch_friction_anchors", ()):
                        self._project(side, anchor, 1, frames[side], None, sign, event[b], event[r], None)

    def observation(self, sim_time, images, metadata):
        duration = float(sim_time - self.last_time)
        for side in self.mounts:
            group = images["tactile/" + side]
            means = self.impulses[side] / duration if duration else self.impulses[side]
            group["taxel_normal_force_n"] = means[:, :, 0].astype(np.float32)
            group["taxel_shear_magnitude_n"] = means[:, :, 1].astype(np.float32)
            group["taxel_contact_count"] = self.counts[side][0].copy()
            window = dict(
                start_s=self.last_time,
                end_s=sim_time,
                projection_method=self.method,
                shear_location=(
                    "SDK friction anchor"
                    if self.method == "sdk_anchor_v2"
                    else "nearest normal contact to the SDK friction anchor"
                ),
                source_contact_reports=int(self.source_counts[side][0]),
                projected_contact_reports=int(self.counts[side][0].sum()),
            )
            if self.method == "sdk_anchor_v2":
                group["taxel_friction_anchor_count"] = self.counts[side][1].copy()
                window["source_friction_anchors"] = int(self.source_counts[side][1])
                window["projected_friction_anchors"] = int(self.counts[side][1].sum())
                window["wrench_frame"] = "moving pad-local axes, impulse on this pad, first moment about its centre"
                window["signed_by_window"] = {
                    region: {
                        kind: dict(impulse_ns=values[0].tolist(), angular_impulse_nms=values[1].tolist())
                        for kind, values in zip(("normal_points", "friction_anchors"), channels)
                    }
                    for region, channels in zip(("outside", "inside"), self.wrenches[side])
                }
            metadata["tactile_" + side]["force_window"] = window
            self.impulses[side].fill(0)
            self.counts[side].fill(0)
            self.source_counts[side].fill(0)
            self.wrenches[side].fill(0)
        self.last_time = float(sim_time)
