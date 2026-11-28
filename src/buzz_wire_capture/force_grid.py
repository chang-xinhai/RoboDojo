"""Project actual PhysX fingertip contact impulses into physical pad coordinates."""

import numpy as np
from scipy.spatial.transform import Rotation


class PadForceGrid:
    """Integrate contacts across solver substeps in the moving body frame.

    Grids contain forces in newtons averaged over the preceding camera interval.
    Pressure is not estimated because PhysX contact points have no measured
    contact area. A taxel is a spatial bin, not a hardware pressure sensor.
    """

    rows = 40
    cols = 24
    face_tolerance_m = 0.002

    def __init__(self, task, mounts):
        self.articulation = task.robot.view
        self.dt = float(task.sub_dt)
        self.mounts = mounts
        self.labels = {m["parent_path"]: s for s, m in mounts.items()}
        link_names = self.articulation.shared_metatype.link_names
        self.indices = {s: link_names.index(m["parent_path"].rsplit("/", 1)[-1]) for s, m in mounts.items()}
        self.impulses = {s: np.zeros((self.rows, self.cols, 2), dtype=np.float64) for s in mounts}
        self.counts = {s: np.zeros((self.rows, self.cols), dtype=np.uint32) for s in mounts}
        self.source_count = {s: 0 for s in mounts}
        self.last_time = 0.0
        self.control_impulses = {side: np.zeros(3, dtype=np.float64) for side in mounts}
        self.control_time = 0.0

    def sample(self, events):
        links = None
        for event in events:
            for shape, other, other_role in (("shape_a", "shape_b", "role_b"), ("shape_b", "shape_a", "role_a")):
                side = self.labels.get(event[shape].rsplit("/", 1)[0])
                if side is None:
                    continue
                if links is None:
                    links = np.asarray(self.articulation.get_link_transforms())[0]
                mount = self.mounts[side]
                link = links[self.indices[side]]
                rotation = Rotation.from_quat(link[3:]).inv()
                local = rotation.apply(np.asarray(event["position_m"]) - link[:3])
                diff = local - np.asarray(mount["center"])
                normal = np.asarray(mount["normal"])
                right = np.asarray(mount["image_right"])
                down = np.cross(normal, right)
                uv = np.array([diff @ right / mount["width_m"] + 0.5, diff @ down / mount["height_m"] + 0.5])
                uv *= [self.cols, self.rows]
                depth = float(diff @ normal)
                valid = bool(
                    np.all(uv >= 0) and uv[0] < self.cols and uv[1] < self.rows and abs(depth) <= self.face_tolerance_m
                )
                f_local = rotation.apply(np.asarray(event["force_n"]))
                compression = float(abs(f_local @ normal))
                shear = float(np.linalg.norm(f_local - normal * (f_local @ normal)))
                projection = dict(
                    side=side,
                    other_shape=event[other],
                    other_role=event[other_role],
                    local_position_m=local.tolist(),
                    face_offset_m=depth,
                    taxel_uv=uv.tolist(),
                    in_pad_window=valid,
                    geometric_touch=event["touching"],
                    solver_contact_type="overlap_or_touch" if event["touching"] else "contact_offset",
                    normal_force_magnitude_n=compression,
                    tangential_force_magnitude_n=shear,
                )
                event.setdefault("pad_contacts", []).append(projection)
                self.source_count[side] += 1
                if valid:
                    # The pair impulse acts on shape_a; shape_b receives its opposite.
                    on_pad = f_local if shape == "shape_a" else -f_local
                    self.control_impulses[side] += self.dt * np.array(
                        [-on_pad @ normal, on_pad @ right, on_pad @ down]
                    )
                    col, row = uv.astype(int)
                    self.impulses[side][row, col] += self.dt * np.array([compression, shear])
                    self.counts[side][row, col] += 1

    def control_observation(self, sim_time):
        """Consume one control interval independently of the camera integration window."""
        duration = sim_time - self.control_time
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("Invalid control force interval")
        result = {}
        for side, impulse in self.control_impulses.items():
            mean = impulse / duration if duration else np.zeros(3)
            if not np.isfinite(mean).all():
                raise ValueError(f"Invalid pad force on {side}")
            result[side] = dict(
                normal_force_n=float(mean[0]),
                shear_force_xy_n=mean[1:].tolist(),
                force_window_start_s=self.control_time,
                force_sim_time_s=float(sim_time),
                force_valid=bool(duration),
                force_source="physx_pad_window",
            )
        for impulse in self.control_impulses.values():
            impulse.fill(0.0)
        self.control_time = float(sim_time)
        return result

    def observation(self, sim_time, images, metadata):
        duration = float(sim_time - self.last_time)
        for side in self.mounts:
            name = "tactile/" + side
            means = self.impulses[side] / duration if duration else self.impulses[side].copy()
            images[name]["taxel_normal_force_n"] = means[:, :, 0].astype(np.float32)
            images[name]["taxel_shear_magnitude_n"] = means[:, :, 1].astype(np.float32)
            images[name]["taxel_contact_count"] = self.counts[side].copy()
            metadata["tactile_" + side]["force_window"] = dict(
                start_s=self.last_time,
                end_s=sim_time,
                source_contact_reports=self.source_count[side],
                projected_contact_reports=int(self.counts[side].sum()),
            )
            self.impulses[side].fill(0.0)
            self.counts[side].fill(0)
            self.source_count[side] = 0
        self.last_time = float(sim_time)
