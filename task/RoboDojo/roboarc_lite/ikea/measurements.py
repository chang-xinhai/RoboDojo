"""Present target-engine contact and velocity measurements to the released rules."""
from types import SimpleNamespace
import numpy as np
import mujoco


class Contacts:
    """Subset of MjContact used by the release. Force vectors act on geom2."""
    def __init__(self, geoms, positions, normals, separation, forces):
        n = len(geoms)
        geoms = np.asarray(geoms, dtype=int).reshape(n, 2)
        self.geom1, self.geom2 = geoms.T
        self.pos = np.asarray(positions, dtype=float).reshape(n, 3)
        self.dist = np.asarray(separation, dtype=float)
        self.efc_address = np.arange(n, dtype=int)
        self.force = np.asarray(forces, dtype=float).reshape(n, 3)
        normal = np.asarray(normals, dtype=float).reshape(n, 3)
        if n:
            lengths = np.linalg.norm(normal, axis=1)
            if np.any(lengths < 1e-10):
                raise ValueError("PhysX contact with no normal")
            normal = normal / lengths[:, None]
        # World-to-contact basis. The two tangents preserve any tangential
        # component actually supplied by the target contact-report API.
        tangent = np.zeros((n, 3))
        tangent[np.arange(n), np.argmin(abs(normal), axis=1)] = 1.
        tangent -= normal * np.sum(tangent * normal, axis=1)[:, None]
        if n:
            tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        self.frame = np.stack((normal, tangent, np.cross(normal, tangent)), axis=1)
        self.local = np.einsum("nij,nj->ni", self.frame, self.force)

    def __len__(self):
        return len(self.geom1)

    def __getitem__(self, index):
        return ContactSlice(self, index) if isinstance(index, slice) else SimpleNamespace(
            geom1=self.geom1[index], geom2=self.geom2[index], pos=self.pos[index],
            frame=self.frame[index], dist=self.dist[index], efc_address=self.efc_address[index])


class ContactSlice:
    def __init__(self, table, index):
        self.geom1 = table.geom1[index]
        self.geom2 = table.geom2[index]

    def __len__(self):
        return len(self.geom1)


class MeasuredData:
    def __init__(self, projected):
        self.raw = projected
        self.contacts = Contacts([], [], [], [], [])

    def __getattr__(self, name):
        return getattr(self.raw, name)

    @property
    def contact(self):
        return self.contacts

    @property
    def ncon(self):
        return len(self.contacts)

    @property
    def efc_force(self):
        return self.contacts.local[:, 0]


class MeasurementFunctions:
    """Keep source geometry math and read kinematics from measured qpos/qvel."""
    def __getattr__(self, name):
        return getattr(mujoco, name)

    @staticmethod
    def mj_objectVelocity(model, data, kind, body_id, target, local):
        mujoco.mj_objectVelocity(model, data.raw, kind, body_id, target, local)

    @staticmethod
    def mj_contactForce(model, data, index, result):
        result[:] = 0.
        result[:3] = data.contacts.local[index]

    @staticmethod
    def mj_kinematics(model, data):
        mujoco.mj_kinematics(model, data.raw)

    @staticmethod
    def mj_forward(model, data):
        # The physics state has already been sampled. A source support probe
        # calls mj_forward after restoring that sampled state.
        mujoco.mj_kinematics(model, data.raw)
        mujoco.mj_comPos(model, data.raw)
        mujoco.mj_comVel(model, data.raw)
