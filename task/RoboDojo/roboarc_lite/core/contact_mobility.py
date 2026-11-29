"""Compute contact-normal inverse effective mass at a world point using actual PhysX tensors."""

import numpy as np
from scipy.spatial.transform import Rotation


class NormalMobility:
    def __init__(self, env, rigid_view):
        self.view = rigid_view
        paths = {path: i for i, path in enumerate(rigid_view.prim_paths)}
        self.articulations = []
        self.articulated = {}
        for _, articulation, _, _, _ in env.arts:
            names = articulation.shared_metatype.link_names
            root = articulation.prim_paths[0]
            for link_index, name in enumerate(names):
                index = paths.get(f"{root}/{name}")
                if index is not None:
                    self.articulated[index] = (len(self.articulations), link_index)
            self.articulations.append(articulation)
        self.refresh()

    def refresh(self):
        self.inverse_mass = self.view.get_inv_masses().reshape(-1).astype(float)
        self.local_com = self.view.get_coms()[:, :3].astype(float)

    def evaluate(self, first, second, points, normals, poses, world_inverse):
        frame = Rotation.from_quat(poses[:, 3:])
        centers = poses[:, :3] + frame.apply(self.local_com)
        static = len(centers)
        result = np.zeros(len(points))
        articulation_rows = {}
        tensors = {}
        for slot, (left, right, point, normal) in enumerate(zip(first, second, points, normals, strict=True)):
            for index, sign in ((left, -1), (right, 1)):
                if index == static:
                    continue
                rotation_axis = np.cross(point - centers[index], normal)
                if index not in self.articulated:
                    result[slot] += self.inverse_mass[index] + rotation_axis @ world_inverse[index] @ rotation_axis
                    continue
                arm, link = self.articulated[index]
                view = self.articulations[arm]
                if arm not in tensors:
                    jac = view.get_jacobians()[0].astype(float)
                    mass = view.get_generalized_mass_matrices()[0].astype(float)
                    # PhysX returns link inertias and rotor armature in separate tensors.
                    armature = view.get_dof_armatures()[0]
                    joint_ids = np.arange(len(mass) - len(armature), len(mass))
                    mass[joint_ids, joint_ids] += armature
                    tensors[arm] = (jac, mass)
                    articulation_rows[arm] = np.zeros((len(points), mass.shape[0]))
                jac, mass = tensors[arm]
                base_offset = view.max_links - len(jac)
                if link < base_offset:
                    continue
                row = jac[link - base_offset]
                articulation_rows[arm][slot] += sign * (normal @ row[:3] + rotation_axis @ row[3:])
        for arm, rows in articulation_rows.items():
            nonzero = np.any(rows, axis=1)
            if np.any(nonzero):
                active = rows[nonzero]
                solved = np.linalg.solve(tensors[arm][1], active.T).T
                result[nonzero] += np.einsum("ij,ij->i", active, solved)
        return result
