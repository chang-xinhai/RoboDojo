"""Present target-engine contact and velocity measurements to the released rules."""
from types import SimpleNamespace
import numpy as np
import mujoco


class Contacts:
    """Subset of MjContact used by the release. Force vectors act on geom2."""
    def __init__(self, geoms, positions, normals, separation, forces, exclude=None):
        n = len(geoms)
        geoms = np.asarray(geoms, dtype=int).reshape(n, 2)
        self.geom1, self.geom2 = geoms.T
        self.pos = np.asarray(positions, dtype=float).reshape(n, 3)
        self.dist = np.asarray(separation, dtype=float)
        self.efc_address = np.arange(n, dtype=int)
        if exclude is not None:
            self.efc_address[np.asarray(exclude, dtype=bool)] = -1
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

    @property
    def exclude(self):
        return (self.efc_address < 0).astype(int)

    @classmethod
    def from_physx(cls, window, events):
        selected = list(window.rows(events))
        # The SDK reports its normal and force on A. MuJoCo publishes force on B.
        return cls([(c["geom_a"], c["geom_b"]) for c, _ in selected],
                   [c["position_m"] for c, _ in selected],
                   [-np.asarray(c["normal"]) for c, _ in selected],
                   [c["separation_m"] for c, _ in selected],
                   [-np.asarray(c["force_n"]) for c, _ in selected],
                   [flag for _, flag in selected])

    def __getitem__(self, index):
        return ContactSlice(self, index) if isinstance(index, slice) else SimpleNamespace(
            geom1=self.geom1[index], geom2=self.geom2[index], pos=self.pos[index],
            frame=self.frame[index], dist=self.dist[index], exclude=int(self.efc_address[index] < 0),
            efc_address=self.efc_address[index])


class ContactSlice:
    def __init__(self, table, index):
        self.geom1 = table.geom1[index]
        self.geom2 = table.geom2[index]
        self.efc_address = table.efc_address[index]
        self.exclude = (self.efc_address < 0).astype(int)

    def __len__(self):
        return len(self.geom1)


class MeasuredData:
    # mj_step updates contacts, integrates q/v, and leaves these derived
    # fields at the beginning of the just-solved step until the next forward.
    _body_fields = ("xpos", "xquat", "xmat", "xipos", "ximat", "subtree_com", "cvel")

    def __init__(self, projected, model=None):
        self.raw = projected
        self.kinematics = mujoco.MjData(model) if model is not None else projected
        self.sample_body_fields()
        self.contacts = Contacts([], [], [], [], [])

    def sample_body_fields(self):
        if self.kinematics is not self.raw:
            for field in self._body_fields:
                getattr(self.kinematics, field)[:] = getattr(self.raw, field)

    def __getattr__(self, name):
        if name in self._body_fields:
            return getattr(self.kinematics, name)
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
        mujoco.mj_objectVelocity(model, data.kinematics, kind, body_id, target, local)

    @staticmethod
    def mj_contactForce(model, data, index, result):
        result[:] = 0.
        result[:3] = data.contacts.local[index]

    @staticmethod
    def mj_kinematics(model, data):
        mujoco.mj_kinematics(model, data.raw)
        data.sample_body_fields()

    @staticmethod
    def mj_forward(model, data):
        # The physics state has already been sampled. A source support probe
        # calls mj_forward after restoring that sampled state.
        mujoco.mj_kinematics(model, data.raw)
        mujoco.mj_comPos(model, data.raw)
        mujoco.mj_comVel(model, data.raw)
        data.sample_body_fields()
