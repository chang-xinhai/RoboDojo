"""Observe the released Fiber pad/strand surface intersections on live PhysX actor poses."""
import mujoco
import numpy as np
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation

from ..core.contacts import source_pair_filter


class FiberPadTouch:
    """Fiber's zero-margin box pads and capsule strands use the configuration before the solve."""

    birth_source = "physx_initial_shape_overlap_and_source_fiber_surfaces"
    substep_source = "physx_substep_contacts_and_source_fiber_surfaces"

    def __init__(self, env):
        model = self.model = env.model
        collector = env.source_world._contact_collector
        self.boxes = np.flatnonzero((collector.role == collector.robot_code) & (collector.part == 1)
                                    & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX))
        self.strands = np.flatnonzero((collector.role == collector.names.index("fiber_strand"))
                                      & (model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE))
        geom_ids = self.ids = np.r_[self.boxes, self.strands]
        if (len(self.boxes), len(self.strands)) != (4, 160):
            raise ValueError("Fiber09 pad/strand contact roles do not match the released collision shapes")

        allowed = source_pair_filter(model, env.author)
        self.allowed = np.array([[allowed(int(g), int(h)) for h in self.strands] for g in self.boxes])
        self.pairs = {(int(self.boxes[i]), int(self.strands[j])) for i, j in np.argwhere(self.allowed)}
        explicit = env.contact_window.explicit
        pair_ids = [explicit[tuple(sorted(pair))] for pair in self.pairs if tuple(sorted(pair)) in explicit]
        override = model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)
        if (np.any(model.geom_margin[geom_ids]) or np.any(model.geom_gap[geom_ids])
                or np.any(model.pair_margin[pair_ids]) or np.any(model.pair_gap[pair_ids])
                or (override and model.opt.o_margin != 0)):
            raise ValueError("Fiber09 surface readout requires its released zero contact margins and gaps")

        paths, translations, rotations = [], [], []
        cache = UsdGeom.XformCache()
        for geom in geom_ids:
            owner = env.author.paths[int(env.author.owner[model.geom_bodyid[geom]])]
            shape = env.stage.GetPrimAtPath(env.author.shapes[geom])
            relative, _ = cache.ComputeRelativeTransform(shape, env.stage.GetPrimAtPath(owner))
            transform = Gf.Transform(relative)
            quat = transform.GetRotation().GetQuat()
            paths.append(owner)
            translations.append(transform.GetTranslation())
            rotations.append([*quat.GetImaginary(), quat.GetReal()])
        self.actors = env.simview.create_rigid_body_view(list(dict.fromkeys(paths)))
        indices = {path: i for i, path in enumerate(self.actors.prim_paths)}
        self.actor_indices = np.array([indices[p] for p in paths])
        self.translation = np.asarray(translations, dtype=np.float64)
        self.rotation = Rotation.from_quat(rotations).as_matrix()
        self.radii_squared = (model.geom_rbound[self.boxes, None] + model.geom_rbound[self.strands]) ** 2
        self.geometry = mujoco.MjData(model)
        self.penetrating = {}

    def describe(self):
        return dict(box_pad_geoms=self.boxes.tolist(), capsule_strand_geoms=self.strands.tolist(),
                    eligible_pairs=len(self.pairs), phase="start_of_physx_solver_substep",
                    distance="released box/capsule surfaces at measured rigid actor poses",
                    force="measured PhysX contact forces; null when no solver manifold exists")

    def capture(self):
        """Read the integration-start transforms once. Only original signed distances enter the role sensor."""
        self.penetrating = self.intersections(np.asarray(self.actors.get_transforms())[self.actor_indices])

    def intersections(self, actors):
        """Measure signed distances from the SDK xyz/xyzw actor poses in source shape order."""
        rotations = Rotation.from_quat(actors[:, 3:]).as_matrix()
        centers = np.einsum("nij,nj->ni", rotations, self.translation) + actors[:, :3]
        n = len(self.boxes)
        delta = centers[:n, None, :] - centers[None, n:, :]
        broadphase = np.einsum("ijk,ijk->ij", delta, delta) <= self.radii_squared
        nearby = np.argwhere(broadphase & self.allowed)
        penetrating = {}
        if not len(nearby):
            return penetrating
        local_ids = np.unique(np.r_[nearby[:, 0], n + nearby[:, 1]])
        ids = self.ids[local_ids]
        self.geometry.geom_xpos[ids] = centers[local_ids]
        self.geometry.geom_xmat[ids] = (rotations[local_ids] @ self.rotation[local_ids]).reshape(-1, 9)
        for i, j in nearby:
            pair = int(self.boxes[i]), int(self.strands[j])
            distance = float(mujoco.mj_geomDistance(self.model, self.geometry, *pair, 1.0, None))
            # At exactly zero the source's zero-margin constraint is inactive (exclude=1).
            if distance < 0.0:
                penetrating[pair] = distance
        return penetrating

    def contacts(self, solver_contacts):
        """Produce role observations; each measured PhysX force keeps its original vector and shape order."""
        seen = set()
        for contact in solver_contacts:
            pair = (contact["geom_a"], contact["geom_b"])
            if pair not in self.pairs:
                pair = pair[::-1]
            if pair not in self.pairs:
                yield contact
                continue
            if pair in self.penetrating:
                yield dict(contact, separation_m=self.penetrating[pair])
                seen.add(pair)
        for pair in sorted(self.penetrating.keys() - seen):
            yield dict(geom_a=pair[0], geom_b=pair[1], separation_m=self.penetrating[pair], force_n=None)
